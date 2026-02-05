"""
LLM Steering Demo - Clean Chat Interface
"""

import streamlit as st
import time
from steering_engine import MultiModalSteeringEngine

# Page config
st.set_page_config(
    page_title="LLM Steering Chat",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean chat interface
st.markdown("""
<style>
    /* Main container */
    .main {
        background-color: #ffffff;
    }
    
    /* Header */
    .chat-header {
        font-size: 2rem;
        font-weight: 600;
        color: #2c3e50;
        padding: 1rem 0;
        border-bottom: 2px solid #ecf0f1;
        margin-bottom: 1.5rem;
    }
    
    /* Chat messages */
    .chat-message {
        padding: 1.2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        font-size: 1rem;
        line-height: 1.6;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    .user-message {
        background-color: #f0f4f8;
        border-left: 4px solid #3498db;
    }
    
    .assistant-message {
        background-color: #ffffff;
        border: 1px solid #e1e8ed;
        border-left: 4px solid #2ecc71;
    }
    
    .baseline-message {
        background-color: #fff5f5;
        border: 1px solid #ffe0e0;
        border-left: 4px solid #e74c3c;
    }
    
    /* Message labels */
    .message-label {
        font-size: 0.9rem;
        font-weight: 600;
        color: #7f8c8d;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .message-content {
        color: #2c3e50;
        white-space: pre-wrap;
        word-wrap: break-word;
    }
    
    /* Input area */
    .stTextArea textarea {
        font-size: 1rem;
        border-radius: 8px;
        border: 2px solid #e1e8ed;
    }
    
    /* Buttons */
    .stButton button {
        font-size: 1rem;
        font-weight: 500;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    """Load steering engine (cached)"""
    with st.spinner("🔄 Loading SmolLM2-1.7B model... This may take a minute."):
        try:
            engine = MultiModalSteeringEngine()
            engine.create_steering_vectors()
            return engine
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
            st.stop()


def initialize_session_state():
    """Initialize session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'steering_enabled' not in st.session_state:
        st.session_state.steering_enabled = True
    if 'steering_mode' not in st.session_state:
        st.session_state.steering_mode = 'legal'
    if 'show_baseline' not in st.session_state:
        st.session_state.show_baseline = True


def render_message(message):
    """Render a single message"""
    if message['role'] == 'user':
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="message-label">👤 You</div>
            <div class="message-content">{message['content']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    elif message['role'] == 'assistant':
        # Steered response
        mode = message.get('mode', 'baseline')
        mode_icons = {
            'legal': '⚖️',
            'funny': '😄',
            'polite': '🎩',
            'finance': '💰',
            'baseline': '🤖'
        }
        icon = mode_icons.get(mode, '🤖')
        label = f"{mode.title()} Mode" if mode != 'baseline' else "Baseline"
        
        st.markdown(f"""
        <div class="chat-message assistant-message">
            <div class="message-label">{icon} Assistant ({label})</div>
            <div class="message-content">{message['content']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    elif message['role'] == 'baseline':
        # Baseline response
        st.markdown(f"""
        <div class="chat-message baseline-message">
            <div class="message-label">🔴 Baseline (No Steering)</div>
            <div class="message-content">{message['content']}</div>
        </div>
        """, unsafe_allow_html=True)


def main():
    initialize_session_state()
    
    # Header
    st.markdown('<div class="chat-header">🎭 LLM Steering Chat Demo</div>', unsafe_allow_html=True)
    
    # Load engine
    engine = load_engine()
    
    # Sidebar controls
    with st.sidebar:
        st.markdown("### ⚙️ Steering Controls")
        
        # Steering toggle
        steering_enabled = st.toggle(
            "🎚️ Enable Steering",
            value=st.session_state.steering_enabled,
            help="Turn ON to activate personality transformation"
        )
        st.session_state.steering_enabled = steering_enabled
        
        if steering_enabled:
            st.success("✅ Steering ACTIVE")
        else:
            st.info("ℹ️ Steering OFF - Using baseline model")
        
        st.markdown("---")
        
        # Mode selection (only if steering enabled)
        mode_options = {
            "legal": "⚖️ Legal Professional",
            "funny": "😄 Humorous Comedian",
            "polite": "🎩 Gracious Professional",
            "finance": "💰 Financial Analyst"
        }
        
        if steering_enabled:
            selected_mode = st.selectbox(
                "Personality Mode:",
                options=list(mode_options.keys()),
                format_func=lambda x: mode_options[x],
                index=list(mode_options.keys()).index(st.session_state.steering_mode)
            )
            st.session_state.steering_mode = selected_mode
            
            # Mode description
            mode_config = engine.STEERING_MODES[selected_mode]
            st.info(f"📝 {mode_config['description']}")
        else:
            st.warning("Enable steering to select a mode")
        
        st.markdown("---")
        
        # Show baseline comparison
        show_baseline = st.checkbox(
            "📊 Show Baseline Comparison",
            value=st.session_state.show_baseline,
            help="Display both baseline and steered responses"
        )
        st.session_state.show_baseline = show_baseline
        
        st.markdown("---")
        
        # Advanced settings
        with st.expander("🔧 Advanced Settings"):
            steering_strength = st.slider(
                "Steering Strength",
                min_value=0.1,
                max_value=1.0,
                value=0.2,
                step=0.05,
                disabled=not steering_enabled,
                help="Higher values = stronger personality (0.2 recommended)"
            )
            
            temperature = st.slider(
                "Temperature",
                min_value=0.3,
                max_value=1.0,
                value=0.7,
                step=0.1,
                help="Controls randomness"
            )
            
            max_tokens = st.slider(
                "Max Response Length",
                min_value=50,
                max_value=200,
                value=100,
                step=25,
                help="Maximum tokens in response"
            )
        
        st.markdown("---")
        
        # Model info
        st.markdown(f"""
        **📊 Model Info**
        - Model: SmolLM2-1.7B
        - Layers: {engine.num_layers}
        - Steering Layer: {engine.layer_idx}
        - Device: {'GPU' if engine.device == 'cuda' else 'CPU'}
        """)
        
        st.markdown("---")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("---")
        
        # Example prompts
        st.markdown("### 💡 Example Prompts")
        examples = [
            "Explain what a budget is",
            "What is a contract breach?",
            "How does compound interest work?",
            "What is negligence in law?",
            "Describe artificial intelligence",
        ]
        
        for example in examples:
            if st.button(example, key=f"example_{example[:20]}", use_container_width=True):
                # Add to messages and trigger generation
                st.session_state.messages.append({
                    'role': 'user',
                    'content': example
                })
                st.rerun()
    
    # Main chat area
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            render_message(message)
    
    # Input area at bottom
    st.markdown("---")
    
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_area(
            "Your message:",
            height=100,
            placeholder="Type your message here...",
            key="user_input",
            label_visibility="collapsed"
        )
    
    with col2:
        st.write("")  # Spacing
        send_button = st.button("🚀 Send", use_container_width=True, type="primary")
    
    # Generate responses when send is clicked
    if send_button and user_input.strip():
        # Add user message
        st.session_state.messages.append({
            'role': 'user',
            'content': user_input
        })
        
        # Generate responses
        with st.spinner("Generating responses..."):
            try:
                # Generate baseline if comparison is enabled
                if show_baseline:
                    baseline_response = engine.generate_text(
                        user_input,
                        use_steering=False,
                        max_new_tokens=max_tokens,
                        temperature=temperature
                    )
                    
                    st.session_state.messages.append({
                        'role': 'baseline',
                        'content': baseline_response
                    })
                
                # Generate steered response
                if steering_enabled:
                    steered_response = engine.generate_text(
                        user_input,
                        use_steering=True,
                        steering_mode=st.session_state.steering_mode,
                        steering_coeff=steering_strength,
                        max_new_tokens=max_tokens,
                        temperature=temperature
                    )
                    
                    st.session_state.messages.append({
                        'role': 'assistant',
                        'content': steered_response,
                        'mode': st.session_state.steering_mode
                    })
                else:
                    # Just baseline if steering is off
                    if not show_baseline:
                        baseline_response = engine.generate_text(
                            user_input,
                            use_steering=False,
                            max_new_tokens=max_tokens,
                            temperature=temperature
                        )
                    
                    st.session_state.messages.append({
                        'role': 'assistant',
                        'content': baseline_response,
                        'mode': 'baseline'
                    })
                
            except Exception as e:
                st.error(f"❌ Error generating response: {str(e)}")
        
        # Rerun to display new messages
        st.rerun()


if __name__ == "__main__":
    main()