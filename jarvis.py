# ==================== REQUIREMENTS ====================
# pip install streamlit streamlit-audiorec streamlit-webrtc google-generativeai whisper pyttsx3 pillow opencv-python av numpy
# Also install ffmpeg for local Whisper (https://ffmpeg.org/)
#
# === How to run ===
# 1) Set your Gemini key:
#    - Windows (PowerShell): $Env:GEMINI_API_KEY = "..."
#    - macOS/Linux: export GEMINI_API_KEY="..."
# 2) (Optional) Set your OpenAI key if you want cloud Whisper STT:
#    - Windows: $Env:OPENAI_API_KEY = "sk-..."
#    - macOS/Linux: export OPENAI_API_KEY="sk-..."
# 3) streamlit run app.py
# ======================================================

# ---------- Standard library ----------
import os                                  # Read environment variables (API keys)
import time                                # Simple sleeps for polling (if needed)
import tempfile                            # Create temporary files on disk
from pathlib import Path                   # Safer path building
import threading                           # Run TTS without blocking the UI
from collections import deque              # Ring buffer to keep the latest video frames
import base64                              # Encode/decode binary data for web transfer

# ---------- Third-party ----------
import numpy as np                         # Image array handling
from PIL import Image                      # Convert video frames to PIL Images for Gemini
import cv2                                 # Computer vision operations for image processing
import streamlit as st                     # Main UI framework
from st_audiorec import st_audiorec        # Press-to-talk mic recording widget
import streamlit.components.v1 as components  # Custom HTML/JS components

# WebRTC for live camera streaming (we use this for the webcam only)
from streamlit_webrtc import (
    webrtc_streamer,                       # Core component rendering a <video> fed by WebRTC
    WebRtcMode,                            # Mode selection (send/recv)
    RTCConfiguration,                      # STUN/TURN servers config if needed
)

# Gemini SDK (text + vision)
try:
    import google.generativeai as genai    # Official Google Generative AI client
except Exception:
    genai = None                           # Graceful fallback if missing

# Whisper STT (local)
try:
    import whisper as whisper_local        # Open-source speech-to-text
except Exception:
    whisper_local = None                   # Graceful fallback if missing

# OpenAI Whisper (cloud) — optional
try:
    from openai import OpenAI              # OpenAI SDK for Whisper API
except Exception:
    OpenAI = None                          # Graceful fallback if missing

# Local TTS
try:
    import pyttsx3                         # Local text-to-speech engine
except Exception:
    pyttsx3 = None                         # Graceful fallback if missing


# =================== Page & Session Setup ===================
st.set_page_config(                        # Configure the page for a meeting-like layout
    page_title="🎥 Live Share + 🎙️ Ask (VLM)",  # Browser tab title
    page_icon="🎥",                        # Browser tab icon
    layout="wide"                          # Use full width layout for better video display
)
st.title("🎥 Live Share + 🎙️ Ask — Rick or Jarvis")  # Main page title
st.caption(                                # Subtitle with instructions
    "Share your screen and/or camera, press-to-talk, and get a vision-aware answer streamed live."
)

# Initialize a rolling buffer to keep the most recent frames from both camera and screen
if "frame_buffer" not in st.session_state:                 # Only create once per session
    st.session_state.frame_buffer = deque(maxlen=16)       # Keep up to ~16 recent frames

# Initialize chat history for the right panel
if "messages" not in st.session_state:                     # Only create once
    st.session_state.messages = []                         # Chat message list

# Initialize WebRTC context for camera
if "webrtc_ctx" not in st.session_state:                   # Track WebRTC context
    st.session_state.webrtc_ctx = None                     # Placeholder for active WebRTC

# Track screen sharing status (best-effort)
if "screen_sharing" not in st.session_state:               # Track if screen sharing is on
    st.session_state.screen_sharing = False                # Initially off

# Store latest captured screen image (thumbnail for vision)
if "screen_image" not in st.session_state:                 # Latest screen frame
    st.session_state.screen_image = None                   # None until captured


# =================== Sidebar Controls ===================
with st.sidebar:                                           # Collapsible settings area
    st.header("Controls")                                  # Sidebar header

    # Persona selection (Jarvis vs Rick)
    persona = st.selectbox(                                # Choose behavior/personality
        "Persona",
        ["Jarvis (friendly)", "Rick Sanchez (strict)"],    # Two distinct personas
        index=0                                            # Default = Jarvis
    )

    # Speech-to-text engine choice
    stt_mode = st.radio(                                   # Choose STT backend
        "Transcription",
        ["Local Whisper (no API)", "OpenAI Whisper API"],  # Two options
        help="Local Whisper needs ffmpeg. OpenAI Whisper uses your OPENAI_API_KEY."
    )

    # Toggle TTS playback of AI reply
    tts_on = st.toggle("Speak reply (pyttsx3)", value=False)  # Enable/disable TTS

    # Gemini API key input (single model used under the hood)
    gemini_key = st.text_input(                             # API key entry
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),              # Pre-fill from env
        type="password",                                    # Hide input
        help="Uses a VLM-capable model (gemini-2.0-flash-exp)."
    )
    # NOTE: We intentionally REMOVED the old 'Video Source' radio.
    # Camera and Screen Share are now independent boxes you can run simultaneously.


# =================== Persona Prompts ===================
PERSONA_TO_SYS = {                                         # System prompts per persona
    "Jarvis (friendly)": (
        "You are Jarvis: warm, encouraging, and highly capable. "
        "Explain clearly, keep it supportive, and propose next steps."
    ),
    "Rick Sanchez (strict)": (
        "You are Rick Sanchez: hyper-intelligent and sardonic, but ultimately helpful. "
        "Be pragmatic, bluntly honest, and efficient. Keep it snappy and useful; avoid being offensive."
    ),
}


# =================== Helper Functions ===================
def ensure_gemini() -> bool:
    """Configure Gemini with the single key once per run; return True if ready."""
    if genai is None:                                      # If the SDK isn't installed
        st.error("Install google-generativeai: pip install google-generativeai")  # Guidance
        return False                                       # Not ready
    key = gemini_key or os.getenv("GEMINI_API_KEY")        # Sidebar > env fallback
    if not key:                                            # No key provided
        st.error("Add GEMINI_API_KEY in sidebar or environment.")                 # Prompt user
        return False                                       # Not ready
    try:
        genai.configure(api_key=key)                       # Configure client
        return True                                        # OK
    except Exception as e:                                  # Any error
        st.error(f"Gemini setup failed: {e}")              # Show error
        return False                                       # Fail


def speak_async(text: str):
    """Speak text in the background so the UI doesn't freeze."""
    if not (tts_on and pyttsx3):                           # If TTS disabled or lib missing
        return                                            # Do nothing
    def _run():                                           # Worker that runs in a thread
        try:
            engine = pyttsx3.init()                       # Init engine
            engine.say(text)                              # Queue text
            engine.runAndWait()                           # Speak
        except Exception:
            pass                                          # Ignore TTS errors
    threading.Thread(target=_run, daemon=True).start()    # Fire-and-forget


def process_screen_capture(image_data_url: str) -> bool:
    """Decode a base64 dataURL from the screen component, resize, and push to buffer."""
    try:
        header, encoded = image_data_url.split(',', 1)    # Strip 'data:image/png;base64,...'
        image_bytes = base64.b64decode(encoded)           # Base64 -> bytes
        import io                                        # Local import for BytesIO
        image = Image.open(io.BytesIO(image_bytes))       # Bytes -> PIL Image

        w, h = image.size                                 # Original dims
        scale = 320 / max(h, w)                           # Target max dim ~320
        if scale < 1.0:                                   # Only downscale
            new_w, new_h = int(w * scale), int(h * scale) # New dims
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)  # High quality

        if image.mode != 'RGB':                           # Ensure RGB
            image = image.convert('RGB')                  # Convert to RGB

        st.session_state.frame_buffer.append(image)       # Push to circular buffer
        st.session_state.screen_image = image             # Keep latest for status
        st.session_state.screen_sharing = True            # Mark screen share active
        return True                                       # Success
    except Exception as e:
        st.error(f"Error processing screen capture: {e}") # Report error
        return False                                      # Fail


# =================== Screen Sharing Component ===================
def create_screen_share_component():
    """Render a custom HTML/JS screen-share box that can run alongside the camera."""
    # NOTE: We use a postMessage → small bridge to Streamlit to hand off base64 frames.
    screen_share_html = """
    <div style="text-align: center; padding: 12px; border: 1px solid #e5e7eb; border-radius: 10px;">
      <video id="screenVideo" style="width: 100%; max-width: 720px; aspect-ratio: 16/6; border-radius: 8px; background:#000" autoplay muted></video>
      <div style="margin-top: 12px;">
        <button id="startShare" onclick="startScreenShare()" style="margin: 4px; padding: 8px 14px;">Start Screen Share</button>
        <button id="stopShare"  onclick="stopScreenShare()"  style="margin: 4px; padding: 8px 14px;" disabled>Stop</button>
        <button id="captureFrame" onclick="captureFrame()"   style="margin: 4px; padding: 8px 14px;" disabled>Capture</button>
      </div>
      <div id="status" style="margin-top: 6px; font-weight: 600; color:#6b7280;">Idle</div>
      <canvas id="hiddenCanvas" style="display:none;"></canvas>
    </div>

    <script>
      // Keep basic references to DOM nodes.
      let mediaStream = null;
      const video  = document.getElementById('screenVideo');
      const canvas = document.getElementById('hiddenCanvas');
      const ctx    = canvas.getContext('2d');
      let captureInterval = null;

      // Ask the browser to share a screen/window/tab.
      async function startScreenShare() {
        try {
          mediaStream = await navigator.mediaDevices.getDisplayMedia({
            video: { width: {ideal: 1920}, height: {ideal:1080}, frameRate:{max:10} },
            audio: false
          });
          video.srcObject = mediaStream;

          // Enable / disable buttons appropriately.
          document.getElementById('startShare').disabled   = true;
          document.getElementById('stopShare').disabled    = false;
          document.getElementById('captureFrame').disabled = false;

          // Update status text and color.
          const s = document.getElementById('status');
          s.textContent = 'Screen sharing active';
          s.style.color = 'green';

          // Automatically capture a frame every 2 seconds.
          captureInterval = setInterval(captureFrame, 2000);

          // When the user stops sharing from the browser UI, clean up.
          mediaStream.getVideoTracks()[0].onended = () => stopScreenShare();

          // Inform Streamlit that screen sharing is now on.
          window.parent.postMessage({ type: 'screen_status', on: true }, '*');
        } catch (err) {
          // If something fails (blocked, unsupported), show an error.
          const s = document.getElementById('status');
          s.textContent = 'Error: ' + err.message;
          s.style.color = 'red';
          console.error(err);
        }
      }

      // Stop the screen stream and timers.
      function stopScreenShare() {
        if (mediaStream) {
          mediaStream.getTracks().forEach(t => t.stop());
          mediaStream = null;
        }
        video.srcObject = null;

        if (captureInterval) {
          clearInterval(captureInterval);
          captureInterval = null;
        }

        document.getElementById('startShare').disabled   = false;
        document.getElementById('stopShare').disabled    = true;
        document.getElementById('captureFrame').disabled = true;

        const s = document.getElementById('status');
        s.textContent = 'Screen sharing stopped';
        s.style.color = 'orange';

        // Inform Streamlit that screen sharing is now off.
        window.parent.postMessage({ type: 'screen_status', on: false }, '*');
      }

      // Convert current video frame to a PNG data URL and send it to Streamlit.
      function captureFrame() {
        if (!video.videoWidth || !video.videoHeight) return;

        canvas.width  = video.videoWidth;
        canvas.height = video.videoHeight;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        const imageDataUrl = canvas.toDataURL('image/png');

        // Post the frame to Streamlit (handled by the bridge below).
        window.parent.postMessage({ type: 'screen_capture', data: imageDataUrl }, '*');

        const s = document.getElementById('status');
        s.textContent = 'Frame captured @ ' + new Date().toLocaleTimeString();
        s.style.color = 'blue';
      }
    </script>
    """
    components.html(screen_share_html, height=430)       # Render the component box


# =================== Video Frame Processing (Camera) ===================
def video_frame_callback(frame): #Process frame function
    """Called for each webcam frame; push a small RGB copy into our buffer."""
    try:
        img = frame.to_ndarray(format="bgr24")               # AV frame -> BGR numpy
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)           # BGR -> RGB
        h, w, _ = rgb.shape                                  # Dimensions
        scale = 320 / max(h, w)                              # Target max 320
        if scale < 1.0:                                      # Downscale only
            new_w, new_h = int(w * scale), int(h * scale)    # New dims
            rgb = cv2.resize(rgb, (new_w, new_h))            # Resize
        pil_image = Image.fromarray(rgb)                     # Numpy -> PIL
        st.session_state.frame_buffer.append(pil_image)      # Push to buffer
    except Exception as e:
        st.error(f"Camera frame processing error: {e}")      # Report
    return frame                                             # Show video as-is


# =================== Main Layout ===================
left, right = st.columns([3, 2], gap="large")                # 3/5 = video surface, 2/5 = chat

# -------- LEFT: Meeting Surface (Camera + Screen Share + Mic controls) --------
with left:
    st.subheader("Meeting Surface")                          # Section header

    # Build a two-column grid for the TWO independent video boxes.
    cam_col, share_col = st.columns(2, gap="large")          # Side-by-side like Teams

    # --- CAMERA BOX (left) ---
    with cam_col:
        st.markdown("#### 📷 Camera")                        # Camera header

        camera_on = st.toggle("Enable Camera", value=False)  # Teams-like camera toggle
        if camera_on:                                        # Only start WebRTC if enabled
            st.info("📷 Camera active — allow browser permission if prompted.")
            rtc_config = RTCConfiguration({                  # STUN for NAT traversal
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            })
            webrtc_ctx = webrtc_streamer(                    # Start webcam stream
                key="live_camera",                           # Unique key
                mode=WebRtcMode.SENDRECV,                    # Send + Receive (default)
                rtc_configuration=rtc_config,                # Use our STUN config
                video_frame_callback=video_frame_callback,   # Process frames
                media_stream_constraints={                   # Request video only
                    "video": True,
                    "audio": False
                },
                async_processing=True,                       # Better perf
            )
            st.session_state.webrtc_ctx = webrtc_ctx         # Save context
        else:
            st.warning("📷 Camera is off")                   # Status if off

    # --- SCREEN SHARE BOX (right) ---
    with share_col:
        st.markdown("#### 🖥️ Screen Share")                  # Screen Share header
        create_screen_share_component()                      # Render custom component

    # Bridge: listen for messages from the screen-share iframe and push to session_state.
    # NOTE: This is a minimal bridge; for production, declare a custom component.
    bridge = """
    <script>
      window.addEventListener('message', (event) => {
        if (!event.data) return;
        // When a frame arrives, pass it to Streamlit to store.
        if (event.data.type === 'screen_capture') {
          const payload = event.data.data;
          // Streamlit 1.x exposes a 'setComponentValue' on iframes rendered via components.html.
          // This sets the value for the most recently rendered component call.
          window.parent.streamlit.setComponentValue(payload);
        }
        // When status toggles, send a simple boolean ping (ignored by Streamlit if not consumed).
        if (event.data.type === 'screen_status') {
          window.parent.streamlit.setComponentValue(event.data.on ? 'STATUS_ON' : 'STATUS_OFF');
        }
      });
    </script>
    """
    components.html(bridge, height=0)                        # Hidden JS bridge

    # If a value has been passed from the bridge, process it.
    # NOTE: Streamlit routes the last setComponentValue to the last components.html call.
    captured = st.session_state.get('screen_capture_data')   # Custom key (optional)
    if captured:                                             # If something was stored
        process_screen_capture(captured)                     # Decode & push to buffer
        del st.session_state['screen_capture_data']          # Clear one-shot value

    # Divider between video boxes and audio controls
    st.write("---")                                         # Horizontal rule

    # --- AUDIO CONTROLS ---
    st.markdown("#### 🎤 Press-to-Talk")                     # Audio header
    st.caption("Hold to record your question, release to send for transcription.")  # Hint
    audio_bytes = st_audiorec()                              # Returns WAV bytes on release

    # When a voice clip is captured, transcribe → call VLM → respond.
    if audio_bytes:                                          # If recording finished
        st.success("🎤 Audio captured! Transcribing your question...")  # Feedback

        # Persist audio to a temp .wav that Whisper expects
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
            tmp_wav.write(audio_bytes)                       # Write bytes to temp file
            tmp_wav.flush()                                  # Flush to disk
            wav_path = Path(tmp_wav.name)                    # Keep path

        transcript = None                                    # Placeholder for STT text

        # Choose transcription backend
        if stt_mode == "Local Whisper (no API)":             # Local path
            if whisper_local is None:                        # Missing library
                st.error("❌ Please install Whisper: `pip install openai-whisper` and install ffmpeg")
            else:
                with st.spinner("🔄 Transcribing with local Whisper..."):  # UX spinner
                    try:
                        model = whisper_local.load_model("base")           # Reasonable size
                        result = model.transcribe(str(wav_path))           # Run STT
                        transcript = (result.get("text", "") or "").strip()# Extract text
                    except Exception as e:
                        st.error(f"Local Whisper failed: {e}")             # Report
        else:                                                # Cloud path
            openai_key = os.getenv("OPENAI_API_KEY")         # Read key
            if OpenAI is None or not openai_key:             # Check availability
                st.error("❌ Set OPENAI_API_KEY environment variable or switch to Local Whisper.")
            else:
                with st.spinner("🔄 Transcribing with OpenAI Whisper..."): # UX spinner
                    try:
                        client = OpenAI(api_key=openai_key)                # Init client
                        with open(wav_path, "rb") as audio_file:           # Open bytes
                            tr = client.audio.transcriptions.create(       # Call API
                                model="whisper-1",
                                file=audio_file,
                                language="en"
                            )
                        transcript = tr.text.strip()                       # Extract text
                    except Exception as e:
                        st.error(f"OpenAI Whisper failed: {e}")            # Report

        # Try to remove temp file (best-effort)
        try:
            wav_path.unlink()
        except:
            pass

        # If we have text, send to Gemini with visual frames for context
        if transcript:
            st.text_area("📝 You said (transcribed):", transcript, height=80)  # Show STT text

            # Save the user message to the history
            st.session_state.messages.append({"role": "user", "content": transcript})

            # Gather up to 8 most recent visual frames (camera + screen)
            recent_frames = list(st.session_state.frame_buffer)[-8:]

            # If Gemini is ready, generate a response conditioned on frames
            if not ensure_gemini():
                ai_response = "⚠️ Please set your GEMINI_API_KEY to enable AI responses."
            else:
                try:
                    model = genai.GenerativeModel(                          # Create model
                        model_name="gemini-2.0-flash-exp",                  # VLM model
                        system_instruction=PERSONA_TO_SYS[persona]          # Persona tone
                    )

                    # Compose the conversation parts
                    parts = []                                             # Payload list
                    parts.append({"text": (
                        "You are in a live session. The user may be sharing their screen and/or camera. "
                        "Use any provided images as current visual context and answer their question. "
                        "Reference visible UI/text precisely when helpful."
                    )})

                    if recent_frames:                                      # If we have frames
                        parts.extend(recent_frames)                        # Add PIL Images
                        st.info(f"🖼️ Using {len(recent_frames)} recent frames for visual context")
                    else:
                        st.warning("📷 No video frames captured yet. Responding without visual context.")

                    parts.append({"text": f"User question: {transcript}"}) # Add the question

                    # Generate with streaming for responsiveness
                    with st.spinner("🤖 Analyzing visuals and generating response..."):
                        stream = model.generate_content(                   # Start streaming
                            parts,
                            stream=True,
                            generation_config={"max_output_tokens": 1000, "temperature": 0.7}
                        )
                        ai_response = ""                                   # Accumulator
                        ph = st.empty()                                    # Placeholder
                        for chunk in stream:                               # Read chunks
                            chunk_text = getattr(chunk, "text", "") or ""  # Extract text
                            ai_response += chunk_text                      # Append
                            ph.text(f"🤖 AI Response: {ai_response}")      # Live update
                        ph.empty()                                         # Clear placeholder
                except Exception as e:
                    ai_response = f"❌ AI Error: {type(e).__name__}: {str(e)}"  # Fallback
                    st.error(f"Failed to generate AI response: {e}")            # Report

            # Save assistant reply to history
            st.session_state.messages.append({"role": "assistant", "content": ai_response})

            # Speak the reply if requested
            speak_async(ai_response)

            # Final success toast
            st.success("✅ Response generated and added to chat!")
        else:
            st.error("❌ Could not transcribe your audio. Please try again.")


# -------- RIGHT: Chat Panel (conversation history + manual input) --------
with right:
    st.subheader("💬 Chat History")                           # Chat header

    chat_container = st.container()                           # Scrollable chat area
    with chat_container:
        if not st.session_state.messages:                     # If empty
            st.info("👋 Start by recording a voice message or typing below!")
        else:
            for i, message in enumerate(st.session_state.messages):  # Iterate messages
                with st.chat_message(message["role"]):        # Role bubble
                    st.markdown(message["content"])           # Show text
                    if i == len(st.session_state.messages) - 1:
                        st.caption("Just now")                # Timestamp hint

    st.write("---")                                          # Separator
    st.markdown("#### ✏️ Type Message (Alternative)")        # Manual input header

    typed_message = st.chat_input(                           # Chat input box
        "Type your question here (alternative to voice)...",
        key="manual_text_input"
    )

    if typed_message:                                        # On Enter
        st.session_state.messages.append({"role": "user", "content": typed_message})  # Save user msg

        if ensure_gemini():                                   # If model ready
            try:
                model = genai.GenerativeModel(                # Model instance
                    model_name="gemini-2.0-flash-exp",
                    system_instruction=PERSONA_TO_SYS[persona]
                )
                parts = [{"text": "Live session context. Analyze any provided images and respond."}]
                recent_frames = list(st.session_state.frame_buffer)[-8:]  # Collect frames
                if recent_frames:
                    parts.extend(recent_frames)               # Add frames if any
                    st.info(f"🖼️ Using {len(recent_frames)} frames for context")
                parts.append({"text": f"User message: {typed_message}"})  # Add text

                with st.chat_message("assistant"):            # Live stream reply
                    ph = st.empty()
                    full = ""
                    for chunk in model.generate_content(parts, stream=True):
                        chunk_text = getattr(chunk, "text", "") or ""
                        full += chunk_text
                        ph.markdown(full)
                st.session_state.messages.append({"role": "assistant", "content": full})  # Save reply
                speak_async(full)                               # Optional TTS
            except Exception as e:
                err = f"Sorry, I couldn't process your message: {str(e)}"
                with st.chat_message("assistant"):
                    st.markdown(err)
                st.session_state.messages.append({"role": "assistant", "content": err})

    # Clear chat button
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat History", type="secondary"):
            st.session_state.messages = []
            st.rerun()                                        # Refresh UI


# =================== Status Information ===================
with st.sidebar:
    st.write("---")                                          # Divider
    st.subheader("📊 System Status")                        # Status header

    # Frames in buffer
    st.metric("Video Frames Captured", len(st.session_state.frame_buffer))  # Count

    # Recent frames indicator
    if st.session_state.frame_buffer:
        st.success("📸 Recent frames available")
    else:
        st.info("📸 No frames captured yet")

    # Camera status (based on WebRTC context)
    if st.session_state.webrtc_ctx:
        try:
            if st.session_state.webrtc_ctx.state.playing:
                st.success("✅ Camera Stream Active")
            else:
                st.warning("⏸️ Camera Stream Inactive")
        except Exception:
            st.info("📷 Camera state unknown")
    else:
        st.info("📷 Camera not started")

    # Screen share status (best-effort flag updated on capture/status posts)
    if st.session_state.screen_sharing:
        st.success("✅ Screen Share Active")
    else:
        st.info("🖥️ Screen Share Ready")

    # API readiness
    if genai and gemini_key:
        st.success("✅ Gemini AI Ready")
    else:
        st.error("❌ Gemini AI Not Configured")

    # STT readiness
    if whisper_local or (OpenAI and os.getenv("OPENAI_API_KEY")):
        st.success("✅ Speech Recognition Ready")
    else:
        st.error("❌ No Speech Recognition Available")

    # TTS readiness
    if pyttsx3:
        st.success("✅ pyttsx3 Available" + (" (enabled)" if tts_on else " (disabled)"))
    else:
        st.warning("⚠️ pyttsx3 not installed")


# =================== Bridge: receive screen-capture messages ===================
# This tiny HTML listens for messages and stores the latest base64 frame into session_state.
# NOTE: Streamlit doesn't natively expose a global setter; this relies on the same trick as above.
bridge_receiver = """
<script>
  // This creates a 'screen_capture_data' entry on the Streamlit session when frames arrive.
  window.addEventListener('message', (event) => {
    if (event.data && event.data.type === 'screen_capture') {
      // The following API is available to components rendered by `components.html`.
      window.parent.streamlit.setComponentValue(event.data.data);
    }
    if (event.data && event.data.type === 'screen_status') {
      // No-op here; sidebar reads a boolean best-effort flag set by backend when frames are processed.
    }
  });
</script>
"""
components.html(bridge_receiver, height=0)                 # Hidden listener


# =================== Help and Instructions ===================
with st.expander("ℹ️ How to Use This App", expanded=False):
    st.markdown("""
**Two independent boxes**:
- **📷 Camera** toggle (Teams-style) is next to the mic controls.
- **🖥️ Screen Share** has its own Start/Stop and Capture buttons.
- You can run **both at the same time**.

**Tip:** The AI uses up to 8 of the most recent frames (from either source) when answering.
    """)

# =================== Footer ===================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 12px;'>"
    "🎥 Live Share + 🎙️ Ask — Powered by Gemini Vision AI<br>"
    "Built with Streamlit • WebRTC • Custom JavaScript Components"
    "</div>",
    unsafe_allow_html=True
)
