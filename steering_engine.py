"""
LegalSteer Engine - Core steering functionality for making SmolLM2 legally-inclined
Uses manual activation steering with proper calibration
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from typing import List, Tuple, Dict, Optional
import json
import os


class LegalSteeringEngine:
    """Main engine for LLM steering with legal domain focus"""
    
    def __init__(
        self, 
        model_name: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        hf_token: Optional[str] = None
    ):
        """
        Initialize the steering engine
        
        Args:
            model_name: HuggingFace model identifier
            hf_token: HuggingFace access token (optional)
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔧 Initializing LegalSteer Engine on {self.device}...")
        print(f"📦 Model: {model_name}")
        
        # Load model and tokenizer
        print(f"📥 Loading model (this may take a minute)...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                token=hf_token,
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,  # Changed from torch_dtype
                device_map="auto",
                token=hf_token,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
        except Exception as e:
            print(f"\n❌ ERROR loading model: {e}")
            raise
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        # Get model config
        self.num_layers = len(self.model.model.layers)
        self.hidden_size = self.model.config.hidden_size
        print(f"ℹ️  Model has {self.num_layers} layers with hidden size {self.hidden_size}")
            
        self.steering_vector = None
        self.layer_idx = None
        print("✅ Engine initialized successfully!\n")
    
    def create_legal_steering_vector(self, layer_idx: Optional[int] = None) -> None:
        """
        Create steering vector for legal reasoning using positive/negative examples
        
        Args:
            layer_idx: Target layer for steering (defaults to middle layer)
        """
        # Use middle layer if not specified
        if layer_idx is None:
            layer_idx = self.num_layers // 2
        
        print(f"🎯 Creating legal steering vector at layer {layer_idx}/{self.num_layers}...")
        self.layer_idx = layer_idx
        
        # Training samples: (positive_legal, negative_casual)
        training_pairs = [
            # Contract language
            (
                "The contract stipulates that the first party shall indemnify the second party.",
                "The contract says one person protects the other."
            ),
            (
                "Pursuant to the clause, performance is contingent upon conditions precedent.",
                "You have to do it if certain things happen first."
            ),
            
            # Legal reasoning
            (
                "The court must adhere to precedent under stare decisis.",
                "The judge should follow old decisions."
            ),
            (
                "The plaintiff bears the burden of proof by preponderance of evidence.",
                "The person suing has to prove they're right."
            ),
            
            # Formal language
            (
                "Notwithstanding provisions to the contrary, disputes shall be resolved through arbitration.",
                "Arguments will be settled by an arbitrator."
            ),
            (
                "The covenant shall survive termination and remain in effect.",
                "This promise continues after the agreement ends."
            ),
            
            # Legal analysis
            (
                "The defendant owed a duty of care and breached it through negligence.",
                "The defendant was careless."
            ),
            (
                "Force majeure includes acts of God rendering performance impossible.",
                "Natural disasters that make it impossible count."
            ),
        ]
        
        print(f"📊 Computing activation differences from {len(training_pairs)} training pairs...")
        self.steering_vector = self._create_manual_steering_vector(training_pairs, layer_idx)
        print("✅ Legal steering vector created successfully!\n")
    
    def _create_manual_steering_vector(
        self, 
        training_pairs: List[Tuple[str, str]], 
        layer_idx: int
    ) -> 'ManualSteeringVector':
        """
        Manually create steering vector by computing mean activation differences
        
        Args:
            training_pairs: List of (positive, negative) text pairs
            layer_idx: Target layer
            
        Returns:
            Custom steering vector object
        """
        differences = []
        
        for i, (positive_text, negative_text) in enumerate(training_pairs):
            print(f"  Processing pair {i+1}/{len(training_pairs)}...", end='\r')
            
            # Get activations for positive example (legal)
            pos_inputs = self.tokenizer(
                positive_text, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128  # Shorter for better alignment
            ).to(self.device)
            
            with torch.no_grad():
                pos_outputs = self.model(**pos_inputs, output_hidden_states=True)
                pos_hidden = pos_outputs.hidden_states[layer_idx]
                # Mean pool across sequence: (batch, seq, hidden) -> (hidden,)
                pos_activation = pos_hidden[0].mean(dim=0)  # Shape: (hidden_size,)
            
            # Get activations for negative example (casual)
            neg_inputs = self.tokenizer(
                negative_text, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128  # Shorter for better alignment
            ).to(self.device)
            
            with torch.no_grad():
                neg_outputs = self.model(**neg_inputs, output_hidden_states=True)
                neg_hidden = neg_outputs.hidden_states[layer_idx]
                # Mean pool across sequence: (batch, seq, hidden) -> (hidden,)
                neg_activation = neg_hidden[0].mean(dim=0)  # Shape: (hidden_size,)
            
            # Compute difference (positive - negative)
            diff = pos_activation - neg_activation  # Shape: (hidden_size,)
            differences.append(diff)
        
        print(f"  ✓ Processed all {len(training_pairs)} pairs                    ")
        
        # Stack and average: [(hidden,), ...] -> (hidden,)
        mean_diff = torch.stack(differences).mean(dim=0)
        
        # CRITICAL: Normalize the steering vector to prevent overwhelming activations
        vector_norm = torch.norm(mean_diff)
        normalized_diff = mean_diff / (vector_norm + 1e-8)  # Prevent division by zero
        
        print(f"  📐 Steering vector shape: {normalized_diff.shape}")
        print(f"  📏 Original norm: {vector_norm:.4f}, Normalized to: {torch.norm(normalized_diff):.4f}")
        
        return ManualSteeringVector(normalized_diff, layer_idx, self.device)
    
    def generate_text(
        self, 
        prompt: str, 
        use_steering: bool = False,
        steering_coeff: float = 0.3,  # Changed default to 0.3
        max_new_tokens: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """
        Generate text with or without steering
        
        Args:
            prompt: Input prompt
            use_steering: Whether to apply steering
            steering_coeff: Steering strength (0.1 to 1.0 recommended, default 0.3)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated text
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        if use_steering and self.steering_vector is not None:
            # Apply steering during generation
            with self.steering_vector.apply(self.model, steering_coeff):
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1  # Added to prevent repetition
                )
        else:
            # Generate without steering
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the prompt from output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
    def get_activations(self, text: str, layer_idx: Optional[int] = None) -> np.ndarray:
        """
        Extract hidden state activations from a specific layer
        
        Args:
            text: Input text
            layer_idx: Layer to extract from (uses default if None)
            
        Returns:
            Activations as numpy array
        """
        if layer_idx is None:
            layer_idx = self.layer_idx or (self.num_layers // 2)
            
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states[layer_idx]
            # Mean pooling across sequence
            activations = hidden_states[0].mean(dim=0).cpu().numpy()
        
        return activations
    
    def compare_perplexity(self, text: str, use_steering: bool = False, steering_coeff: float = 0.3) -> float:
        """
        Calculate perplexity of text
        
        Args:
            text: Text to evaluate
            use_steering: Whether steering was used
            steering_coeff: Steering coefficient
            
        Returns:
            Perplexity score
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        
        with torch.no_grad():
            if use_steering and self.steering_vector is not None:
                with self.steering_vector.apply(self.model, steering_coeff):
                    outputs = self.model(**inputs, labels=inputs["input_ids"])
            else:
                outputs = self.model(**inputs, labels=inputs["input_ids"])
        
        loss = outputs.loss
        perplexity = torch.exp(loss).item()
        
        return perplexity


class ManualSteeringVector:
    """Custom steering vector implementation"""
    
    def __init__(self, vector: torch.Tensor, layer_idx: int, device: str):
        """
        Initialize steering vector
        
        Args:
            vector: The steering direction vector (shape: hidden_dim) - MUST BE NORMALIZED
            layer_idx: Target layer index
            device: Device (cuda/cpu)
        """
        # Ensure vector is 1D
        if vector.dim() > 1:
            vector = vector.squeeze()
        
        self.vector = vector.to(device)
        self.layer_idx = layer_idx
        self.device = device
        
        print(f"  ✓ Steering vector created with shape: {self.vector.shape}, norm: {torch.norm(self.vector):.4f}")
    
    def apply(self, model, multiplier: float = 0.3, min_token_index: int = 0, **kwargs):
        """
        Context manager to apply steering
        
        Args:
            model: The model to steer
            multiplier: Steering strength (0.1-1.0 recommended)
            min_token_index: Start applying from this token (compatibility arg)
            
        Returns:
            Context manager
        """
        return SteeringContext(self, model, multiplier)


class SteeringContext:
    """Context manager for applying steering vectors"""
    
    def __init__(self, steering_vector: ManualSteeringVector, model, multiplier: float):
        """
        Initialize steering context
        
        Args:
            steering_vector: The steering vector to apply
            model: The model to modify
            multiplier: Strength multiplier
        """
        self.steering_vector = steering_vector
        self.model = model
        self.multiplier = multiplier
        self.hook_handle = None
    
    def __enter__(self):
        """Apply the steering vector via forward hook"""
        def steering_hook(module, input, output):
            """Hook function to add steering vector to activations"""
            # Handle different output formats
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # hidden_states shape: (batch_size, seq_len, hidden_dim)
            # steering vector shape: (hidden_dim,) - normalized
            
            # Reshape steering vector for broadcasting: (1, 1, hidden_dim)
            steering_vec = self.steering_vector.vector.view(1, 1, -1)
            
            # Scale by typical activation magnitude for stability
            # This prevents overwhelming the model's natural activations
            activation_scale = hidden_states.std() + 1e-8
            scaled_steering = steering_vec * activation_scale * self.multiplier
            
            # Add to all positions (broadcasts across batch and sequence dimensions)
            steered = hidden_states + scaled_steering
            
            # Return in the same format as input
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered
        
        # Get the target layer and register hook
        target_layer = self.model.model.layers[self.steering_vector.layer_idx]
        self.hook_handle = target_layer.register_forward_hook(steering_hook)
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Remove the steering vector"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
        return False


def save_steering_vector(engine: LegalSteeringEngine, filepath: str):
    """Save trained steering vector to disk"""
    if engine.steering_vector is None:
        raise ValueError("No steering vector to save")
    
    # Save vector weights
    save_path = filepath.replace('.json', '.pt')
    torch.save({
        'vector': engine.steering_vector.vector.cpu(),
        'layer_idx': engine.steering_vector.layer_idx,
        'model_name': engine.model_name,
        'hidden_size': engine.hidden_size,
        'num_layers': engine.num_layers,
    }, save_path)
    
    # Save metadata
    with open(filepath, 'w') as f:
        json.dump({
            'model_name': engine.model_name,
            'layer_idx': engine.layer_idx,
            'num_layers': engine.num_layers,
            'hidden_size': engine.hidden_size,
            'info': 'Legal domain steering vector for SmolLM2-1.7B',
            'vector_file': save_path
        }, f, indent=2)
    
    print(f"💾 Steering vector saved to {filepath} and {save_path}")


def load_steering_vector(engine: LegalSteeringEngine, filepath: str):
    """Load steering vector from disk"""
    # Load vector weights
    vector_path = filepath.replace('.json', '.pt')
    checkpoint = torch.load(vector_path, map_location=engine.device)
    
    vector = checkpoint['vector'].to(engine.device)
    layer_idx = checkpoint['layer_idx']
    
    engine.steering_vector = ManualSteeringVector(vector, layer_idx, engine.device)
    engine.layer_idx = layer_idx
    
    print(f"📂 Steering vector loaded from {vector_path}")


if __name__ == "__main__":
    # Test the engine
    print("="*70)
    print("🧪 TESTING LEGALSTEER ENGINE WITH SMOLLM2-1.7B")
    print("="*70)
    print()
    
    # Initialize engine
    engine = LegalSteeringEngine()
    
    # Create steering vector
    engine.create_legal_steering_vector()
    
    # Test prompts
    test_prompts = [
        "Explain what happens if someone breaks a contract:",
        "What is negligence in legal terms?",
        "Define force majeure:",
    ]
    
    # Test different steering coefficients
    coefficients = [0.0, 0.2, 0.4, 0.6]
    
    for prompt in test_prompts:
        print("\n" + "="*70)
        print(f"PROMPT: {prompt}")
        print("="*70)
        
        for coeff in coefficients:
            if coeff == 0.0:
                print(f"\n🔴 NO STEERING (coeff={coeff}):")
            else:
                print(f"\n🟢 WITH STEERING (coeff={coeff}):")
            print("-"*70)
            
            response = engine.generate_text(
                prompt, 
                use_steering=(coeff > 0),
                steering_coeff=coeff,
                max_new_tokens=80,
                temperature=0.7
            )
            print(response)
    
    print("\n" + "="*70)
    print("✅ ENGINE TEST COMPLETED!")
    print("="*70)