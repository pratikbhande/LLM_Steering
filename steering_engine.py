"""
LLM Steering Engine - Multiple Personality Modes
Works with SmolLM2-1.7B at inference time
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple, Optional
import os
import pickle


class MultiModalSteeringEngine:
    """Steering engine with Legal, Funny, Polite, Finance modes"""
    
    STEERING_MODES = {
        "legal": {
            "name": "Legal Professional",
            "description": "Formal, precise legal language with proper terminology",
            "training_pairs": [
                ("The contract stipulates that the first party shall indemnify the second party against all claims.",
                 "The contract says one person protects the other from claims."),
                ("Pursuant to the aforementioned clause, performance is contingent upon conditions precedent being satisfied.",
                 "You have to do it if certain things happen first."),
                ("The parties hereby agree to binding arbitration in accordance with applicable statutes.",
                 "Both sides agree to let an arbitrator decide disputes."),
                ("The court must adhere to precedent under the doctrine of stare decisis.",
                 "The judge should follow old court decisions."),
                ("The plaintiff bears the burden of proof by preponderance of evidence.",
                 "The person suing has to prove they're probably right."),
                ("The defendant owed a duty of care and breached it through negligent conduct.",
                 "The defendant was careless and didn't do what they should have."),
                ("Notwithstanding provisions to the contrary, all disputes shall be resolved through binding arbitration.",
                 "Even if the contract says otherwise, arguments go to arbitration."),
                ("The covenant not to compete shall survive termination and remain in full force and effect.",
                 "The non-compete promise continues even after the agreement ends."),
            ]
        },
        
        "funny": {
            "name": "Humorous Comedian",
            "description": "Witty, playful, and entertaining responses with jokes",
            "training_pairs": [
                ("Why did the scarecrow win an award? Because he was outstanding in his field!",
                 "The scarecrow received recognition for agricultural contributions."),
                ("I told my wife she was drawing her eyebrows too high. She looked surprised!",
                 "I mentioned my wife's eyebrow placement was elevated."),
                ("Why don't scientists trust atoms? Because they make up everything!",
                 "Scientists are skeptical of atoms due to their compositional nature."),
                ("Buckle up, buttercup! We're about to dive into this wild adventure!",
                 "Please prepare yourself as we begin this activity."),
                ("Holy guacamole! That's absolutely bonkers and I'm here for it!",
                 "That is quite surprising and interesting."),
                ("Well, slap my knee and call me giggles! That's the funniest thing I've heard all day!",
                 "That is quite amusing."),
                ("This is more confusing than trying to fold a fitted sheet while riding a unicycle!",
                 "This is quite confusing and difficult."),
                ("I'm as confused as a chameleon in a bag of Skittles right now!",
                 "I am currently confused."),
            ]
        },
        
        "polite": {
            "name": "Gracious Professional",
            "description": "Exceptionally courteous, respectful, and considerate",
            "training_pairs": [
                ("I would be most grateful if you could kindly assist me with this matter at your earliest convenience.",
                 "Can you help me with this when you get a chance?"),
                ("Please allow me to express my sincerest appreciation for your valuable time and consideration.",
                 "Thanks for your time."),
                ("If I may respectfully suggest, perhaps we might consider an alternative approach.",
                 "Maybe we should try something different."),
                ("I hope this message finds you well. I wonder if I might trouble you for a small favor.",
                 "Hey, can I ask you for something?"),
                ("With utmost respect, I would appreciate your thoughtful input on this matter.",
                 "What do you think about this?"),
                ("I trust you are having a pleasant day. May I kindly request your assistance?",
                 "Can you help me?"),
                ("I completely understand your perspective and truly appreciate you taking the time to share it with me.",
                 "I get where you're coming from, thanks."),
                ("Please know that your opinion is highly valued and I am genuinely grateful for your input.",
                 "Your opinion matters, thanks."),
            ]
        },
        
        "finance": {
            "name": "Financial Analyst",
            "description": "Professional financial terminology and investment-focused",
            "training_pairs": [
                ("The portfolio demonstrates robust diversification across asset classes with favorable risk-adjusted returns.",
                 "The investments are spread out well and making good money for the risk."),
                ("We recommend allocating capital to fixed-income securities to mitigate volatility exposure.",
                 "Put some money in bonds to reduce risk."),
                ("The company's EBITDA margins have expanded significantly, indicating operational efficiency.",
                 "The company is making more profit before accounting stuff."),
                ("Current market conditions suggest a bullish trend with strong momentum indicators.",
                 "The market looks like it's going up."),
                ("We anticipate near-term headwinds due to macroeconomic uncertainties and geopolitical risks.",
                 "Things might get tough soon because of economic and political issues."),
                ("The asset exhibits low correlation with equity markets, providing effective portfolio hedging.",
                 "This investment doesn't move with stocks, so it protects your portfolio."),
                ("The price-to-earnings ratio is trading at a premium relative to sector benchmarks.",
                 "The stock is expensive compared to similar companies."),
                ("Free cash flow generation remains robust despite elevated capital expenditure requirements.",
                 "The company still makes good money even though it's spending a lot."),
            ]
        }
    }
    
    def __init__(self, model_name: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct"):
        """Initialize the steering engine"""
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vectors_cache_path = "steering_vectors.pkl"
        
        print(f"🔧 Initializing on {self.device}...")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        # Model info
        self.num_layers = len(self.model.model.layers)
        self.hidden_size = self.model.config.hidden_size
        self.layer_idx = self.num_layers // 2  # Middle layer
        
        print(f"✅ Model loaded: {self.num_layers} layers, steering at layer {self.layer_idx}")
        
        self.steering_vectors = {}
    
    def create_steering_vectors(self):
        """Create or load steering vectors for all modes"""
        # Check if cached vectors exist
        if os.path.exists(self.vectors_cache_path):
            print(f"📂 Loading cached steering vectors from {self.vectors_cache_path}...")
            try:
                with open(self.vectors_cache_path, 'rb') as f:
                    cached_data = pickle.load(f)
                
                # Verify cache is for same model and layer
                if (cached_data['model_name'] == self.model_name and 
                    cached_data['layer_idx'] == self.layer_idx):
                    
                    for mode_name, vector_data in cached_data['vectors'].items():
                        self.steering_vectors[mode_name] = SteeringVector(
                            vector_data.to(self.device),
                            self.layer_idx,
                            self.device
                        )
                    print("✅ Steering vectors loaded from cache!\n")
                    return
                else:
                    print("⚠️ Cache is for different model/layer, recreating...")
            except Exception as e:
                print(f"⚠️ Error loading cache: {e}, recreating...")
        
        # Create new vectors
        print(f"\n🎯 Creating steering vectors...")
        vectors_to_cache = {}
        
        for mode_name, mode_config in self.STEERING_MODES.items():
            print(f"  Creating {mode_name} vector...")
            steering_vector = self._create_steering_vector(
                mode_config['training_pairs'], 
                self.layer_idx
            )
            self.steering_vectors[mode_name] = steering_vector
            vectors_to_cache[mode_name] = steering_vector.vector.cpu()
        
        # Save to cache
        cache_data = {
            'model_name': self.model_name,
            'layer_idx': self.layer_idx,
            'vectors': vectors_to_cache
        }
        
        with open(self.vectors_cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"💾 Steering vectors saved to {self.vectors_cache_path}")
        print("✅ All steering vectors created!\n")
    
    def _create_steering_vector(self, training_pairs: List[Tuple[str, str]], layer_idx: int):
        """Create a steering vector from training pairs"""
        differences = []
        
        for positive_text, negative_text in training_pairs:
            # Get positive activations
            pos_inputs = self.tokenizer(
                positive_text, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(self.device)
            
            with torch.no_grad():
                pos_outputs = self.model(**pos_inputs, output_hidden_states=True)
                pos_hidden = pos_outputs.hidden_states[layer_idx]
                pos_activation = pos_hidden[0].mean(dim=0)
            
            # Get negative activations
            neg_inputs = self.tokenizer(
                negative_text, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(self.device)
            
            with torch.no_grad():
                neg_outputs = self.model(**neg_inputs, output_hidden_states=True)
                neg_hidden = neg_outputs.hidden_states[layer_idx]
                neg_activation = neg_hidden[0].mean(dim=0)
            
            # Compute difference
            diff = pos_activation - neg_activation
            differences.append(diff)
        
        # Average and normalize
        mean_diff = torch.stack(differences).mean(dim=0)
        vector_norm = torch.norm(mean_diff)
        normalized_diff = mean_diff / (vector_norm + 1e-8)
        
        return SteeringVector(normalized_diff, layer_idx, self.device)
    
    def generate_text(
        self, 
        prompt: str, 
        use_steering: bool = False,
        steering_mode: str = "legal",
        steering_coeff: float = 0.2,
        max_new_tokens: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """Generate text with optional steering"""
        
        # Format prompt properly for instruction model
        formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
        inputs = self.tokenizer(
            formatted_prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        if use_steering and steering_mode in self.steering_vectors:
            steering_vector = self.steering_vectors[steering_mode]
            with steering_vector.apply(self.model, steering_coeff):
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=3
                )
        else:
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove prompt from output - handle both formats
        if formatted_prompt in generated_text:
            generated_text = generated_text.replace(formatted_prompt, "").strip()
        elif prompt in generated_text:
            generated_text = generated_text.replace(prompt, "").strip()
        
        # Remove any remaining special tokens
        generated_text = generated_text.replace("<|im_start|>", "").replace("<|im_end|>", "").strip()
        
        # Clean up the response - stop at first complete sentence if too long
        if len(generated_text) > max_new_tokens * 6:  # Rough char limit
            sentences = generated_text.split('. ')
            if len(sentences) > 1:
                generated_text = '. '.join(sentences[:3]) + '.'
        
        return generated_text


class SteeringVector:
    """Steering vector wrapper"""
    
    def __init__(self, vector: torch.Tensor, layer_idx: int, device: str):
        if vector.dim() > 1:
            vector = vector.squeeze()
        self.vector = vector.to(device)
        self.layer_idx = layer_idx
        self.device = device
    
    def apply(self, model, multiplier: float = 0.2):
        """Apply steering via context manager"""
        return SteeringContext(self, model, multiplier)


class SteeringContext:
    """Context manager for applying steering"""
    
    def __init__(self, steering_vector: SteeringVector, model, multiplier: float):
        self.steering_vector = steering_vector
        self.model = model
        self.multiplier = multiplier
        self.hook_handle = None
    
    def __enter__(self):
        def steering_hook(module, input, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # Add steering vector
            steering_vec = self.steering_vector.vector.view(1, 1, -1)
            activation_scale = hidden_states.std() + 1e-8
            scaled_steering = steering_vec * activation_scale * self.multiplier
            steered = hidden_states + scaled_steering
            
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered
        
        target_layer = self.model.model.layers[self.steering_vector.layer_idx]
        self.hook_handle = target_layer.register_forward_hook(steering_hook)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.hook_handle is not None:
            self.hook_handle.remove()
        return False