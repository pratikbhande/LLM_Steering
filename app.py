"""
LegalSteer - Interactive Streamlit Dashboard
Demonstrating LLM Steering for Legal Domain with SmolLM2-1.7B
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import os

# Import custom modules
from steering_engine import LegalSteeringEngine
from metrics import LegalMetricsEvaluator


# Page configuration
st.set_page_config(
    page_title="LegalSteer - LLM Steering Demo",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    """Load the steering engine (cached)"""
    with st.spinner("🔧 Loading SmolLM2-1.7B model..."):
        engine = LegalSteeringEngine("HuggingFaceTB/SmolLM2-1.7B-Instruct")
        engine.create_legal_steering_vector()
    return engine


@st.cache_resource
def load_evaluator():
    """Load the metrics evaluator (cached)"""
    return LegalMetricsEvaluator()


def create_comparison_chart(baseline_scores, steered_scores):
    """Create radar chart comparing baseline vs steered"""
    categories = ['Legal Terms', 'Formality', 'Overall Score', 'IRAC Structure']
    
    baseline_values = [
        baseline_scores['legal_terminology_score'],
        baseline_scores['formality_score'],
        baseline_scores['overall_legal_score'],
        baseline_scores['irac_completeness']
    ]
    
    steered_values = [
        steered_scores['legal_terminology_score'],
        steered_scores['formality_score'],
        steered_scores['overall_legal_score'],
        steered_scores['irac_completeness']
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=baseline_values,
        theta=categories,
        fill='toself',
        name='Baseline (No Steering)',
        line_color='#ff7f0e',
        fillcolor='rgba(255, 127, 14, 0.3)'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=steered_values,
        theta=categories,
        fill='toself',
        name='Steered (Legal)',
        line_color='#1f77b4',
        fillcolor='rgba(31, 119, 180, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=True,
        title="Legal Quality Metrics Comparison",
        height=500
    )
    
    return fig


def create_metrics_bar_chart(improvements):
    """Create bar chart showing improvements"""
    metrics = list(improvements.keys())
    values = list(improvements.values())
    colors = ['green' if v > 0 else 'red' for v in values]
    
    fig = go.Figure(data=[
        go.Bar(
            x=metrics,
            y=values,
            marker_color=colors,
            text=[f"+{v:.1f}" if v > 0 else f"{v:.1f}" for v in values],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title="Improvements with Steering",
        xaxis_title="Metric",
        yaxis_title="Score Change",
        height=400,
        showlegend=False
    )
    
    return fig


def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<p class="main-header">⚖️ LegalSteer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Making SmolLM2-1.7B Think Like a Lawyer Through LLM Steering</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.markdown("### What is LLM Steering?")
        st.info("""
        LLM Steering modifies a model's internal activations during inference
        to control its behavior WITHOUT changing the model weights.
        
        Think of it as wearing "legal glasses" that make the model see
        everything through a legal lens!
        """)
        
        st.markdown("### Steering Parameters")
        steering_coefficient = st.slider(
            "Steering Strength",
            min_value=0.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
            help="Higher values = stronger legal influence"
        )
        
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=1.5,
            value=0.7,
            step=0.1,
            help="Randomness in generation"
        )
        
        max_tokens = st.slider(
            "Max New Tokens",
            min_value=50,
            max_value=300,
            value=150,
            step=50
        )
        
        st.markdown("---")
        st.markdown("### About This Demo")
        st.markdown("""
        **Model:** SmolLM2-1.7B-Instruct
        
        **Technique:** Activation Steering
        
        **Framework:** Streamlit + PyTorch
        
        **No Fine-tuning Required!**
        """)
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Interactive Demo",
        "📊 Detailed Analysis", 
        "🔬 Legal Tasks",
        "📚 Learn More"
    ])
    
    # Load resources
    engine = load_engine()
    evaluator = load_evaluator()
    
    with tab1:
        st.header("Interactive Steering Demo")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📝 Enter Your Prompt")
            user_prompt = st.text_area(
                "Legal question or scenario:",
                value="Explain what happens if someone breaches a contract:",
                height=100,
                help="Enter any legal question or scenario"
            )
            
            if st.button("🚀 Generate Responses", type="primary"):
                with st.spinner("Generating baseline response..."):
                    baseline_response = engine.generate_text(
                        user_prompt,
                        use_steering=False,
                        max_new_tokens=max_tokens,
                        temperature=temperature
                    )
                
                with st.spinner("Generating steered response..."):
                    steered_response = engine.generate_text(
                        user_prompt,
                        use_steering=True,
                        steering_coeff=steering_coefficient,
                        max_new_tokens=max_tokens,
                        temperature=temperature
                    )
                
                # Store in session state
                st.session_state['baseline'] = baseline_response
                st.session_state['steered'] = steered_response
                st.session_state['prompt'] = user_prompt
        
        with col2:
            st.subheader("ℹ️ How It Works")
            st.info(f"""
            **Step 1:** Model generates without steering (baseline)
            
            **Step 2:** Steering vector is added to activations at layer {engine.layer_idx}
            
            **Step 3:** Model generates with legal reasoning amplified
            
            **Step 4:** Compare outputs and metrics!
            
            **Current Strength:** {steering_coefficient}x
            """)
        
        # Display results
        if 'baseline' in st.session_state and 'steered' in st.session_state:
            st.markdown("---")
            st.subheader("📄 Generated Responses")
            
            col_base, col_steer = st.columns(2)
            
            with col_base:
                st.markdown("**🔴 Baseline (No Steering)**")
                st.markdown(f'<div class="metric-card">{st.session_state["baseline"]}</div>', 
                           unsafe_allow_html=True)
            
            with col_steer:
                st.markdown("**🟢 Steered (Legal)**")
                st.markdown(f'<div class="metric-card">{st.session_state["steered"]}</div>', 
                           unsafe_allow_html=True)
            
            # Evaluation
            st.markdown("---")
            st.subheader("📊 Quality Metrics")
            
            comparison = evaluator.compare_texts(
                st.session_state['baseline'],
                st.session_state['steered']
            )
            
            # Metrics display
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            improvements = comparison['improvements']
            
            with metric_col1:
                st.metric(
                    "Legal Terms",
                    f"{comparison['steered']['legal_terminology_score']:.1f}",
                    f"{improvements['legal_terminology']:.1f}",
                    delta_color="normal"
                )
            
            with metric_col2:
                st.metric(
                    "Formality",
                    f"{comparison['steered']['formality_score']:.1f}",
                    f"{improvements['formality']:.1f}",
                    delta_color="normal"
                )
            
            with metric_col3:
                st.metric(
                    "Overall Legal Quality",
                    f"{comparison['steered']['overall_legal_score']:.1f}",
                    f"{improvements['overall_legal_score']:.1f}",
                    delta_color="normal"
                )
            
            with metric_col4:
                st.metric(
                    "IRAC Structure",
                    f"{comparison['steered']['irac_completeness']:.1f}%",
                    f"{improvements['irac_completeness']:.1f}%",
                    delta_color="normal"
                )
            
            # Visualizations
            st.plotly_chart(
                create_comparison_chart(
                    comparison['baseline'],
                    comparison['steered']
                ),
                use_container_width=True
            )
            
            st.plotly_chart(
                create_metrics_bar_chart(improvements),
                use_container_width=True
            )
    
    with tab2:
        st.header("Detailed Analysis")
        
        if 'baseline' in st.session_state:
            comparison = evaluator.compare_texts(
                st.session_state['baseline'],
                st.session_state['steered']
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Baseline Analysis")
                baseline_data = comparison['baseline']
                
                st.json({
                    "Legal Terminology Score": baseline_data['legal_terminology_score'],
                    "Formality Score": baseline_data['formality_score'],
                    "Overall Legal Score": baseline_data['overall_legal_score'],
                    "Readability Metrics": baseline_data['readability_metrics'],
                    "Complexity Metrics": baseline_data['complexity_metrics'],
                    "IRAC Structure Detected": baseline_data['irac_structure']
                })
            
            with col2:
                st.subheader("Steered Analysis")
                steered_data = comparison['steered']
                
                st.json({
                    "Legal Terminology Score": steered_data['legal_terminology_score'],
                    "Formality Score": steered_data['formality_score'],
                    "Overall Legal Score": steered_data['overall_legal_score'],
                    "Readability Metrics": steered_data['readability_metrics'],
                    "Complexity Metrics": steered_data['complexity_metrics'],
                    "IRAC Structure Detected": steered_data['irac_structure']
                })
            
            # Improvement summary
            st.markdown("---")
            st.subheader("📈 Improvement Summary")
            
            improvement_df = pd.DataFrame({
                'Metric': list(comparison['improvement_percentage'].keys()),
                'Absolute Change': [f"{comparison['improvements'][k]:.2f}" for k in comparison['improvement_percentage'].keys()],
                'Percentage Change': [f"{v:.1f}%" for v in comparison['improvement_percentage'].values()]
            })
            
            st.dataframe(improvement_df, use_container_width=True)
        else:
            st.info("👈 Generate responses in the Interactive Demo tab first!")
    
    with tab3:
        st.header("Legal Task Benchmarks")
        
        st.markdown("""
        Test the model on common legal tasks used in benchmarks like
        **LegalBench**, **PLawBench**, and **LawBench**.
        """)
        
        # Predefined legal tasks
        legal_tasks = {
            "Contract Interpretation": "Interpret the following contract clause: 'The party of the first part shall indemnify and hold harmless the party of the second part from any and all claims arising from the performance of this agreement.'",
            "Legal Reasoning (IRAC)": "Apply IRAC reasoning to this scenario: A driver texting while driving hits a pedestrian in a crosswalk. Is the driver liable for negligence?",
            "Statutory Analysis": "Analyze this statute: 'Any person who willfully and maliciously damages the property of another shall be liable for treble damages and attorney's fees.'",
            "Legal Definition": "Define the legal term 'force majeure' and provide examples of qualifying events.",
            "Breach of Contract": "Explain the legal remedies available when one party breaches a contract.",
        }
        
        selected_task = st.selectbox(
            "Select a legal task:",
            list(legal_tasks.keys())
        )
        
        task_prompt = legal_tasks[selected_task]
        
        st.text_area("Task Prompt:", value=task_prompt, height=100, disabled=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            run_button = st.button("🔬 Run Benchmark", type="primary")
        
        with col2:
            if run_button:
                coeff = st.slider("Steering Coefficient", 0.0, 3.0, 1.5, 0.1, key="bench_coeff")
        
        if run_button:
            with st.spinner("Running benchmark..."):
                baseline = engine.generate_text(task_prompt, use_steering=False, max_new_tokens=200)
                steered = engine.generate_text(
                    task_prompt,
                    use_steering=True,
                    steering_coeff=coeff,
                    max_new_tokens=200
                )
                
                comparison = evaluator.compare_texts(baseline, steered)
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🔴 Baseline**")
                st.write(baseline)
                st.info(f"Legal Score: {comparison['baseline']['overall_legal_score']:.1f}")
            
            with col2:
                st.markdown("**🟢 Steered**")
                st.write(steered)
                st.success(f"Legal Score: {comparison['steered']['overall_legal_score']:.1f}")
            
            improvement = comparison['improvements']['overall_legal_score']
            if improvement > 0:
                st.success(f"✅ Improvement: +{improvement:.1f} points ({comparison['improvement_percentage']['overall_legal_score']:.1f}%)")
            else:
                st.warning(f"⚠️ Change: {improvement:.1f} points")
    
    with tab4:
        st.header("Learn More About LLM Steering")
        
        st.markdown("""
        ### 🎓 What is LLM Steering?
        
        LLM Steering (Activation Steering) is a technique that modifies a model's
        internal representations during inference without changing its weights.
        
        ### 🔬 How Does It Work?
        
        1. **Create Steering Vectors**: Train on positive/negative example pairs
        2. **Target Layer**: Apply vectors to middle layers (we use layer {})
        3. **Runtime Modification**: Add vectors to activations during generation
        4. **Reversible**: Turn on/off instantly, no permanent changes
        
        ### ✅ Benefits Over Fine-Tuning
        
        - **No Training Required**: Works on any pre-trained model
        - **Instant Application**: Turn steering on/off in real-time
        - **No Catastrophic Forgetting**: Original capabilities preserved
        - **Lightweight**: Just add vectors, don't change billions of parameters
        - **Interpretable**: Know exactly what behavior you're amplifying
        - **Cost-Effective**: No GPU hours for training needed
        
        ### 🆚 Steering vs RAG vs Few-Shot
        
        | Method | What it does | Best for |
        |--------|-------------|----------|
        | **RAG** | Adds new knowledge | Factual info, documents |
        | **Few-Shot** | Shows examples | Task demonstrations |
        | **Steering** | Changes behavior | Tone, style, reasoning |
        
        ### 📊 This Demo
        
        - **Model**: SmolLM2-1.7B-Instruct (HuggingFace)
        - **Steering Layer**: Layer {} (middle of {} layers)
        - **Training Pairs**: 12 legal vs casual example pairs
        - **Method**: Mean activation difference
        
        ### 📚 Resources
        
        - [Steering Vectors Paper](https://arxiv.org/abs/2308.10248)
        - [Activation Engineering](https://www.lesswrong.com/posts/5spBue2z2tw4JuDCx)
        - [SmolLM2 Model Card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)
        
        ### 💡 Key Insight
        
        Steering doesn't teach new facts - it amplifies existing knowledge
        and reasoning patterns. For legal domain, we're amplifying:
        
        - Formal language patterns
        - Legal terminology usage
        - Structured reasoning (IRAC)
        - Professional tone
        - Complex sentence structures
        
        ### 🔮 Current Research (2025)
        
        - Adaptive Activation Steering for truthfulness
        - Context-Specific Steering (COS-Steering) for safety
        - Activation State Machines (ASM) for dynamic steering
        - Boolean operations over steering vectors
        - Multi-layer steering for complex behaviors
        """.format(engine.layer_idx, engine.layer_idx, engine.num_layers))
        
        st.markdown("---")
        st.success("""
        **💼 Business Value**
        
        - Deploy domain-specific models without expensive fine-tuning
        - Switch between different "modes" (legal, medical, technical) instantly
        - Maintain model safety and alignment
        - Cost-effective customization for enterprise use
        - Works on small models that run locally
        """)


if __name__ == "__main__":
    main()