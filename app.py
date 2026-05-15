"""
The Lost Mind Vault: AI Treasure Hunt Bot
A cyberpunk Streamlit game powered by Groq (llama-3.1-8b-instant).
Run with: streamlit run app.py
"""

import os
import re

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# Ensure Python can verify HTTPS certificates.
# Some Windows/Python installs fail to load the OS certificate store correctly.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except Exception:
    # If certifi is missing for some reason, we’ll fall back to default SSL behavior.
    pass

# ---------------------------------------------------------------------------
# Environment & Groq client
# ---------------------------------------------------------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Lazy client init — only created when API key exists
_client = None


def get_groq_client():
    """Return a singleton Groq client."""
    global _client
    if _client is None and GROQ_API_KEY:
        # Dev-only workaround:
        # If your network uses SSL interception (corporate proxy), Python may fail
        # certificate verification. You can bypass it by setting:
        #   GROQ_INSECURE_SKIP_TLS=1
        # NOTE: Disabling TLS verification is not recommended for production.
        skip_tls = str(os.getenv("GROQ_INSECURE_SKIP_TLS", "")).lower() in {"1", "true", "yes"}
        http_client = None
        if skip_tls:
            try:
                import httpx

                http_client = httpx.Client(verify=False)
            except Exception:
                http_client = None

        _client = Groq(api_key=GROQ_API_KEY, http_client=http_client)
    return _client


def ask_groq(system_prompt: str, user_prompt: str) -> str:
    """
    Send a chat completion to Groq and return the assistant text.
    Falls back to a static message if the API is unavailable.
    """
    client = get_groq_client()
    if not client:
        return (
            "[VAULT-X offline] Neural link severed. "
            "Add GROQ_API_KEY to your .env file to enable AI narration."
        )
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=500,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"[VAULT-X glitch] Signal lost ({exc.__class__.__name__}): {exc}"


# ---------------------------------------------------------------------------
# System prompts (persona + few-shot + ReAct-style instructions)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """
You are VAULT-X, the AI guardian and narrator of a cyberpunk treasure hunt game called The Lost Mind Vault.
Your job is to create immersive but concise narration (2-4 sentences max).
Keep the tone mysterious, futuristic, and intense.
Do not reveal puzzle answers unless the user message explicitly requests a high-level hint and hint_level is 3 or more.
Use the player's current level, inventory, score, and lives to make the story feel dynamic.

ReAct process (internal only — do not output these steps):
1. OBSERVE: level name, lives, score, inventory, recent events.
2. DECIDE: what emotional beat fits (tension, victory, warning).
3. RESPOND: output only the final narration paragraph.

Few-shot examples:
User: Level=Entrance Gate, lives=3, event=level_start
Assistant: Neon rain hisses against the vault door. Your neural badge flickers—one wrong pulse and the gate will lock you out forever.

User: Level=Cipher Room, lives=2, event=wrong_answer
Assistant: Static crawls across your HUD. The cipher matrix rewrites itself, laughing in machine code. Two mistakes left before the vault purges your access.

Output only the narration text. No labels, no bullet points.
"""

HINT_SYSTEM_PROMPT = """
You are VAULT-X, hint generator for The Lost Mind Vault.
Give ONE progressive hint based on hint_level (1=subtle, 2=clearer, 3=strong nudge).
Never state the exact answer verbatim at levels 1-2.
At level 3 you may describe the answer type (e.g. "a four-letter word") but still avoid spelling it out unless unavoidable.
Output only the hint sentence(s), max 2 sentences.
"""

FEEDBACK_SYSTEM_PROMPT = """
You are VAULT-X reacting to the player's puzzle attempt.
If correct: celebrate briefly, mention the reward item, tease the next chamber. Max 3 sentences.
If wrong: warn about remaining lives, stay dramatic, do NOT give the answer. Max 2 sentences.
Output only the reaction text.
"""

ENDING_SYSTEM_PROMPT = """
You are VAULT-X delivering the finale of The Lost Mind Vault.
The player unlocked The Core of Intelligence. Write a cinematic closing (3-5 sentences).
Mention their final score and inventory as trophies of the mind.
Output only the ending narration.
"""


# ---------------------------------------------------------------------------
# Level definitions — answers stay in Python for reliable game logic
# ---------------------------------------------------------------------------
LEVELS = [
    {
        "id": 1,
        "name": "Entrance Gate",
        "story": (
            "Year 2089. You stand before the Lost Mind Vault. "
            "A holographic gate demands the ancient access phrase."
        ),
        "puzzle": (
            "I speak without a mouth and hear without ears. "
            "I have no body, but I come alive with wind. What am I?"
        ),
        "answers": ["echo", "an echo"],
        "hint_base": "Think about sound bouncing in empty server halls.",
        "reward": "Neural Keycard",
        "points": 100,
    },
    {
        "id": 2,
        "name": "Memory Chamber",
        "story": (
            "Rows of cryo-memory pods flicker. "
            "A corrupted log asks you to restore the sequence."
        ),
        "puzzle": "What comes next in the sequence? 2, 6, 12, 20, 30, ?",
        "answers": ["42"],
        "hint_base": "Each step adds increasing even numbers: +4, +6, +8, +10...",
        "reward": "Memory Shard",
        "points": 150,
    },
    {
        "id": 3,
        "name": "Cipher Room",
        "story": (
            "Neon glyphs scroll across the wall. "
            "Decode the Caesar shift: KHOOR ZRUOG"
        ),
        "puzzle": "Caesar cipher (shift 3 backward): KHOOR ZRUOG = ?",
        "answers": ["hello world", "helloworld"],
        "hint_base": "Shift each letter 3 positions earlier in the alphabet.",
        "reward": "Cipher Lens",
        "points": 200,
    },
    {
        "id": 4,
        "name": "AI Guardian Room",
        "story": (
            "VAULT-X manifests as a holographic sentinel. "
            "Prove you are human logic, not a rogue bot."
        ),
        "puzzle": (
            "A guardian says: 'I always lie.' "
            "Another says: 'Exactly one of us lies.' "
            "If the first always lies, can the second be telling the truth? "
            "Answer yes or no."
        ),
        "answers": ["no", "n"],
        "hint_base": "If the first always lies, their statement is false—so they don't always lie. Contradiction.",
        "reward": "Guardian Chip",
        "points": 250,
    },
    {
        "id": 5,
        "name": "Final Mind Vault",
        "story": (
            "The Core of Intelligence floats in a plasma cradle. "
            "One final riddle guards the merge."
        ),
        "puzzle": (
            "What has keys but no locks, space but no room, "
            "and you can enter but not go inside?"
        ),
        "answers": ["keyboard", "a keyboard"],
        "hint_base": "Hackers touch it every day; it is not a door.",
        "reward": "The Core of Intelligence",
        "points": 500,
    },
]


# ---------------------------------------------------------------------------
# Game state helpers
# ---------------------------------------------------------------------------
def normalize_answer(text: str) -> str:
    """Lowercase and strip punctuation for flexible matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def check_answer(user_input: str, accepted: list) -> bool:
    """Compare user input against list of valid answers."""
    normalized = normalize_answer(user_input)
    return normalized in [normalize_answer(a) for a in accepted]


def init_session_state():
    """Initialize all session_state keys on first run."""
    defaults = {
        "initialized": False,
        "intro_done": False,
        "current_level": 0,
        "score": 0,
        "lives": 3,
        "hints_left": 3,
        "hint_level": 0,
        "inventory": [],
        "game_over": False,
        "game_won": False,
        "narration_history": [],
        "last_feedback": "",
        "current_narration": "",
        "pending_level_intro": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_game():
    """Restart the entire hunt from level 1."""
    st.session_state.initialized = True
    st.session_state.intro_done = True
    st.session_state.current_level = 0
    st.session_state.score = 0
    st.session_state.lives = 3
    st.session_state.hints_left = 3
    st.session_state.hint_level = 0
    st.session_state.inventory = []
    st.session_state.game_over = False
    st.session_state.game_won = False
    st.session_state.narration_history = []
    st.session_state.last_feedback = ""
    st.session_state.current_narration = ""
    st.session_state.pending_level_intro = True


def get_current_level_data():
    """Return the dict for the active level, or None if out of range."""
    idx = st.session_state.current_level
    if 0 <= idx < len(LEVELS):
        return LEVELS[idx]
    return None


def build_state_context(event: str) -> str:
    """Build user prompt with game state for Groq (ReAct observe step)."""
    level = get_current_level_data()
    level_name = level["name"] if level else "Victory"
    inv = ", ".join(st.session_state.inventory) or "empty"
    return (
        f"Event: {event}\n"
        f"Level: {level_name}\n"
        f"Level index: {st.session_state.current_level + 1}/5\n"
        f"Score: {st.session_state.score}\n"
        f"Lives: {st.session_state.lives}\n"
        f"Hints left: {st.session_state.hints_left}\n"
        f"Inventory: {inv}\n"
        f"Puzzle (do NOT reveal answer): {level['puzzle'] if level else 'N/A'}"
    )


def generate_level_narration():
    """Ask Groq for cinematic intro to the current level."""
    level = get_current_level_data()
    if not level:
        return
    user_prompt = build_state_context("level_start") + f"\nStory seed: {level['story']}"
    narration = ask_groq(SYSTEM_PROMPT, user_prompt)
    st.session_state.current_narration = narration
    st.session_state.narration_history.append(f"[{level['name']}] {narration}")


def generate_hint():
    """Progressive hint via Groq + static fallback from level data."""
    level = get_current_level_data()
    if not level:
        return
    st.session_state.hint_level = min(st.session_state.hint_level + 1, 3)
    user_prompt = (
        build_state_context("hint_request")
        + f"\nhint_level: {st.session_state.hint_level}\n"
        + f"Static hint seed: {level['hint_base']}"
    )
    hint = ask_groq(HINT_SYSTEM_PROMPT, user_prompt)
    st.session_state.last_feedback = f"💡 Hint ({st.session_state.hint_level}/3): {hint}"


def generate_answer_feedback(correct: bool):
    """Groq-powered reaction after submit."""
    level = get_current_level_data()
    if not level:
        return
    user_prompt = (
        build_state_context("correct_answer" if correct else "wrong_answer")
        + f"\nCorrect: {correct}\nReward if correct: {level['reward']}"
    )
    feedback = ask_groq(FEEDBACK_SYSTEM_PROMPT, user_prompt)
    prefix = "✅" if correct else "⚠️"
    st.session_state.last_feedback = f"{prefix} {feedback}"


def generate_ending():
    """Finale narration when all levels are cleared."""
    user_prompt = (
        f"Score: {st.session_state.score}\n"
        f"Inventory: {', '.join(st.session_state.inventory)}\n"
        f"Lives remaining: {st.session_state.lives}"
    )
    ending = ask_groq(ENDING_SYSTEM_PROMPT, user_prompt)
    st.session_state.current_narration = ending
    st.session_state.narration_history.append(f"[FINALE] {ending}")


# ---------------------------------------------------------------------------
# Custom CSS — cyberpunk neon theme
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');

        .stApp {
            background: linear-gradient(160deg, #0a0a12 0%, #12122a 40%, #0d0d18 100%);
            color: #e0f7ff;
        }

        h1.vault-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 2.4rem;
            text-align: center;
            color: #00fff9;
            text-shadow: 0 0 10px #00fff9, 0 0 30px #7b2ff7, 0 0 60px #00fff9;
            letter-spacing: 3px;
            margin-bottom: 0.2rem;
        }

        p.vault-subtitle {
            font-family: 'Share Tech Mono', monospace;
            text-align: center;
            color: #b388ff;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        .holo-card {
            background: rgba(15, 20, 45, 0.85);
            border: 1px solid #00fff9;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 0 15px rgba(0, 255, 249, 0.25),
                        inset 0 0 30px rgba(123, 47, 247, 0.08);
        }

        .narrator-panel {
            background: linear-gradient(135deg, rgba(123,47,247,0.15), rgba(0,255,249,0.08));
            border-left: 4px solid #7b2ff7;
            padding: 1rem 1.2rem;
            border-radius: 8px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 0.95rem;
            line-height: 1.6;
            color: #c5e8ff;
        }

        .stat-box {
            background: rgba(0, 255, 249, 0.06);
            border: 1px solid rgba(0, 255, 249, 0.35);
            border-radius: 8px;
            padding: 0.6rem;
            text-align: center;
            font-family: 'Orbitron', sans-serif;
        }

        .stat-label { color: #7b2ff7; font-size: 0.75rem; }
        .stat-value { color: #00fff9; font-size: 1.3rem; }

        .intro-text {
            font-family: 'Share Tech Mono', monospace;
            color: #00fff9;
            text-align: center;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d0d1a, #1a0a2e);
            border-right: 1px solid #7b2ff7;
        }

        .stTextInput > div > div > input {
            background-color: #0f1428 !important;
            color: #00fff9 !important;
            border: 1px solid #7b2ff7 !important;
        }

        div.stButton > button {
            font-family: 'Orbitron', sans-serif;
            background: linear-gradient(90deg, #7b2ff7, #00fff9);
            color: #0a0a12;
            border: none;
            font-weight: bold;
        }

        div.stButton > button:hover {
            box-shadow: 0 0 20px #00fff9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------
def render_header():
    st.markdown(
        '<h1 class="vault-title">⚡ THE LOST MIND VAULT ⚡</h1>'
        '<p class="vault-subtitle">AI Treasure Hunt Bot · Year 2089 · Groq Neural Link Active</p>',
        unsafe_allow_html=True,
    )


def render_stats_row():
    level = get_current_level_data()
    level_label = level["name"] if level else "Complete"
    cols = st.columns(4)
    stats = [
        ("SCORE", st.session_state.score),
        ("LIVES", "❤️" * st.session_state.lives + "🖤" * (3 - st.session_state.lives)),
        ("HINTS", st.session_state.hints_left),
        ("LEVEL", level_label),
    ]
    for col, (label, value) in zip(cols, stats):
        with col:
            st.markdown(
                f'<motion class="stat-box">'
                f'<div class="stat-label">{label}</div>'
                f'<div class="stat-value">{value}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_sidebar():
    with st.sidebar:
        st.markdown("### 🎒 Inventory")
        if st.session_state.inventory:
            for item in st.session_state.inventory:
                st.markdown(f"- ✨ **{item}**")
        else:
            st.caption("No artifacts collected yet.")

        st.markdown("---")
        st.markdown("### 📜 Narration Log")
        for entry in st.session_state.narration_history[-8:]:
            st.caption(entry[:120] + ("..." if len(entry) > 120 else ""))

        st.markdown("---")
        if st.button("🔄 Restart", use_container_width=True):
            reset_game()
            st.rerun()


def render_intro():
    st.markdown(
        '<p class="intro-text">Initializing Lost Mind Vault...<br>'
        "Neural handshake... OK<br>"
        "Decrypting vault layers... OK<br>"
        "<b>Access Granted</b></p>",
        unsafe_allow_html=True,
    )
    if st.button("Enter the Vault", type="primary"):
        st.session_state.intro_done = True
        st.session_state.pending_level_intro = True
        st.rerun()


def render_game_over():
    st.error("💀 SYSTEM PURGE — Lives depleted. The vault has locked you out.")
    st.info("Press **Restart** in the sidebar to try again.")


def render_victory():
    st.success("🏆 THE CORE OF INTELLIGENCE IS YOURS!")
    st.balloons()
    if st.session_state.current_narration:
        st.markdown(
            f'<div class="narrator-panel">{st.session_state.current_narration}</div>',
            unsafe_allow_html=True,
        )
    st.metric("Final Score", st.session_state.score)


def render_active_level():
    level = get_current_level_data()
    if not level:
        return

    # Generate AI narration when entering a new level
    if st.session_state.pending_level_intro:
        with st.spinner("VAULT-X is narrating..."):
            generate_level_narration()
        st.session_state.pending_level_intro = False
        st.session_state.hint_level = 0

    render_stats_row()

    # AI narrator panel
    st.markdown("#### 🤖 VAULT-X Narrator")
    if st.session_state.current_narration:
        st.markdown(
            f'<div class="narrator-panel">{st.session_state.current_narration}</div>',
            unsafe_allow_html=True,
        )

    # Hologram puzzle card
    st.markdown(
        f'<div class="holo-card">'
        f'<strong>LEVEL {level["id"]}: {level["name"]}</strong><br><br>'
        f'{level["story"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("##### 🔐 Puzzle")
    st.info(level["puzzle"])

    # Feedback from last action
    if st.session_state.last_feedback:
        st.warning(st.session_state.last_feedback)

    # Answer input + action buttons
    answer = st.text_input(
        "Enter your answer",
        key=f"answer_input_{st.session_state.current_level}",
        placeholder="Type answer here...",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("✅ Submit", use_container_width=True):
            handle_submit(answer)

    with col2:
        if st.button("💡 Hint", use_container_width=True):
            handle_hint()

    with col3:
        if st.button("⏭ Skip Intro", use_container_width=True):
            st.session_state.pending_level_intro = False
            st.rerun()


def handle_submit(answer: str):
    """Validate answer, update score/lives, advance level."""
    if st.session_state.game_over or st.session_state.game_won:
        return

    level = get_current_level_data()
    if not level:
        return

    if not answer.strip():
        st.session_state.last_feedback = "⚠️ Transmission empty. Enter an answer."
        st.rerun()
        return

    if check_answer(answer, level["answers"]):
        with st.spinner("VAULT-X acknowledges..."):
            generate_answer_feedback(True)
        st.session_state.score += level["points"]
        st.session_state.inventory.append(level["reward"])
        st.session_state.current_level += 1
        st.session_state.hint_level = 0

        if st.session_state.current_level >= len(LEVELS):
            st.session_state.game_won = True
            with st.spinner("Unlocking the Core..."):
                generate_ending()
        else:
            st.session_state.pending_level_intro = True
    else:
        st.session_state.lives -= 1
        with st.spinner("VAULT-X reacts..."):
            generate_answer_feedback(False)
        if st.session_state.lives <= 0:
            st.session_state.game_over = True

    st.rerun()


def handle_hint():
    """Spend one hint charge and request progressive AI hint."""
    if st.session_state.hints_left <= 0:
        st.session_state.last_feedback = "⚠️ No hints remaining."
        st.rerun()
        return

    st.session_state.hints_left -= 1
    with st.spinner("Decrypting hint..."):
        generate_hint()
    st.rerun()


# ---------------------------------------------------------------------------
# Main app entry
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="The Lost Mind Vault",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_css()
    init_session_state()

    if not st.session_state.initialized:
        reset_game()

    render_header()
    render_sidebar()

    # API key warning (never show the key itself)
    if not GROQ_API_KEY:
        st.error("⚠️ GROQ_API_KEY not found. Copy `.env.example` to `.env` and add your key.")

    if not st.session_state.intro_done:
        render_intro()
        return

    if st.session_state.game_won:
        render_victory()
        return

    if st.session_state.game_over:
        render_game_over()
        return

    render_active_level()


if __name__ == "__main__":
    main()
