import os
import uuid
import json
import sqlite3
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from dotenv import load_dotenv
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions
from supabase_auth import SyncSupportedStorage


# =====================================================
# PROJECT SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="AI Clothing Recognizer",
    page_icon="👕",
    layout="wide"
)

# Use the same address that is configured in Supabase Auth > URL Configuration.


# =====================================================
# SUPABASE SETTINGS
# =====================================================

def get_setting(name):
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name)


SUPABASE_URL = get_setting("SUPABASE_URL")
SUPABASE_KEY = get_setting("SUPABASE_KEY")
APP_REDIRECT_URL = get_setting("APP_REDIRECT_URL") or "http://localhost:8501"

if not SUPABASE_URL or not SUPABASE_KEY:
    st.error("Supabase settings are missing.")
    st.stop()


class FlowPKCEStorage(SyncSupportedStorage):
    """Persist a PKCE verifier in a database unique to one recovery request."""

    def __init__(self, storage_id: str):
        # Validate the ID before using it in a filename. Recovery IDs are
        # generated with uuid.uuid4().hex and returned in the recovery URL.
        self.storage_id = uuid.UUID(str(storage_id)).hex
        self._memory = {}
        app_folder = Path.home() / ".ai_clothing_recognizer"
        app_folder.mkdir(parents=True, exist_ok=True)
        self._database_path = app_folder / f"supabase_pkce_{self.storage_id}.sqlite3"
        with sqlite3.connect(self._database_path, timeout=10) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS auth_storage ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def get_item(self, key: str) -> str | None:
        if key.endswith("-code-verifier"):
            with sqlite3.connect(self._database_path, timeout=10) as connection:
                row = connection.execute(
                    "SELECT value FROM auth_storage WHERE key = ?", (key,)
                ).fetchone()
            return row[0] if row else None
        return self._memory.get(key)

    def set_item(self, key: str, value: str) -> None:
        if key.endswith("-code-verifier"):
            with sqlite3.connect(self._database_path, timeout=10) as connection:
                connection.execute(
                    "INSERT INTO auth_storage (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
        else:
            self._memory[key] = value

    def remove_item(self, key: str) -> None:
        if key.endswith("-code-verifier"):
            with sqlite3.connect(self._database_path, timeout=10) as connection:
                connection.execute(
                    "DELETE FROM auth_storage WHERE key = ?", (key,)
                )
        self._memory.pop(key, None)


def new_supabase_client(storage_id=None):
    if storage_id is None:
        storage_id = st.session_state.setdefault(
            "_default_pkce_storage_id", uuid.uuid4().hex
        )
    options = SyncClientOptions(storage=FlowPKCEStorage(str(storage_id)))
    return create_client(SUPABASE_URL, SUPABASE_KEY, options=options)


# =====================================================
# LAYOUT STYLING
# =====================================================

st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    border-radius: 18px;
    padding: 24px 28px;
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 34px;
    font-weight: 750;
    margin-bottom: 12px;
}
.hero p {
    font-size: 16px;
    line-height: 1.7;
}
.stButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    min-height: 43px;
    font-weight: 650;
}
[data-testid="stFileUploader"] {
    border-radius: 14px;
}
[data-testid="stExpander"] {
    border-radius: 12px;
}
.footer {
    text-align: center;
    padding: 25px;
    font-size: 14px;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION + SUPABASE RECOVERY LINK HANDLING
# =====================================================

for key, default in {
    "access_token": None,
    "refresh_token": None,
    "recovery_mode": False,
    "password_reset_success": False,
    "recovery_link_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# Each recovery request has its own random ID. The ID returns in the URL,
# allowing the callback to retrieve only that request's PKCE verifier.
if not st.session_state.recovery_mode and not st.session_state.access_token:
    recovery_code = st.query_params.get("code")
    auth_error = st.query_params.get("error_description")

    if auth_error:
        st.session_state.recovery_link_error = str(auth_error)
        st.query_params.clear()
    elif recovery_code:
        try:
            recovery_id = st.query_params.get("recovery_id")
            if not recovery_id:
                raise RuntimeError(
                    "The recovery link is missing its recovery ID. Please request a new link."
                )
            recovery_id = uuid.UUID(str(recovery_id)).hex
            recovery_redirect_url = f"{APP_REDIRECT_URL.rstrip('/')}?recovery_id={recovery_id}"
            recovery_client = new_supabase_client(recovery_id)
            auth_response = recovery_client.auth.exchange_code_for_session({
                "auth_code": str(recovery_code),
                "redirect_to": recovery_redirect_url,
            })

            if not auth_response.session:
                raise RuntimeError("Supabase did not return a recovery session.")

            st.session_state.access_token = auth_response.session.access_token
            st.session_state.refresh_token = auth_response.session.refresh_token
            st.session_state.recovery_mode = True

            # Remove the one-time code from the address bar after exchange.
            st.query_params.clear()
            st.rerun()
        except Exception as error:
            st.session_state.recovery_link_error = str(error)
            st.query_params.clear()


def get_authenticated_client():
    if not st.session_state.access_token:
        return None

    client = new_supabase_client()
    try:
        client.auth.set_session(
            st.session_state.access_token,
            st.session_state.refresh_token
        )
        session = client.auth.get_session()
        if session:
            st.session_state.access_token = session.access_token
            st.session_state.refresh_token = session.refresh_token
        return client
    except Exception:
        st.session_state.access_token = None
        st.session_state.refresh_token = None
        st.session_state.recovery_mode = False
        return None


# =====================================================
# AI MODEL - V3
# =====================================================

@st.cache_resource
def load_model():
    model_path = BASE_DIR / "best_clothing_model_v3.keras"
    if not model_path.exists():
        raise FileNotFoundError(
            "V3 model file not found: best_clothing_model_v3.keras"
        )
    return tf.keras.models.load_model(model_path)


@st.cache_data
def load_class_names():
    names_path = BASE_DIR / "class_names_v3.json"
    if not names_path.exists():
        raise FileNotFoundError(
            "V3 category file not found: class_names_v3.json"
        )
    with open(names_path, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    class_names = load_class_names()
except Exception as error:
    st.error(f"V3 model loading failed: {error}")
    st.stop()


display_names = {
    "dress": "Dress",
    "hat": "Hat",
    "longsleeve": "Long sleeve",
    "outwear": "Outerwear",
    "pants": "Pants",
    "shirt": "Shirt",
    "shoes": "Shoes",
    "shorts": "Shorts",
    "skirt": "Skirt",
    "t-shirt": "T-shirt"
}

labels = [
    display_names.get(name, name.replace("_", " ").title())
    for name in class_names
]

if model.output_shape[-1] != len(class_names):
    st.error("Model output and category names do not match.")
    st.stop()


# =====================================================
# PREDICTION
# =====================================================

def analyse_image(image):
    image = image.convert("RGB").resize((160, 160))
    array = np.array(image)
    array = np.expand_dims(array, axis=0)
    predictions = model.predict(array, verbose=0)[0]
    indices = np.argsort(predictions)[-3:][::-1]
    return [
        {
            "label": labels[index],
            "confidence": float(predictions[index]) * 100
        }
        for index in indices
    ]


# =====================================================
# SAVE HISTORY
# =====================================================

def save_history(client, user_id, uploaded_file, predictions):
    image_bytes = uploaded_file.getvalue()
    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
        extension = ".jpg"

    image_path = f"{user_id}/{uuid.uuid4().hex}{extension}"
    client.storage.from_("clothing-photos").upload(
        image_path,
        image_bytes,
        file_options={
            "content-type": uploaded_file.type or "image/jpeg",
            "upsert": "false"
        }
    )

    try:
        client.table("prediction_history").insert({
            "user_id": user_id,
            "image_path": image_path,
            "filename": uploaded_file.name,
            "predictions": predictions
        }).execute()
    except Exception:
        client.storage.from_("clothing-photos").remove([image_path])
        raise


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>👕 AI Clothing Recognizer</h1>
    <p>
        Welcome to your intelligent clothing recognition platform.
        <br>
        Upload your clothing photos and let artificial intelligence
        analyse them in seconds.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# PASSWORD RESET SCREEN
# =====================================================

if st.session_state.recovery_link_error:
    st.warning(
        "The password recovery link could not be processed. It may have expired "
        "or already been used. Please request a fresh recovery email."
    )
    with st.expander("Technical detail"):
        st.code(st.session_state.recovery_link_error)

if st.session_state.password_reset_success:
    st.success("Your password has been updated. You can now log in with your new password.")
    st.session_state.password_reset_success = False

if st.session_state.recovery_mode:
    st.title("🔐 Choose a new password")
    st.write("Your recovery link has been verified. Enter your new password below.")

    with st.form("new_password_form"):
        new_password = st.text_input("New password", type="password")
        confirm_password = st.text_input("Confirm new password", type="password")
        submitted = st.form_submit_button("Update Password", use_container_width=True)

    if submitted:
        if len(new_password) < 8:
            st.error("Your password must contain at least 8 characters.")
        elif new_password != confirm_password:
            st.error("The passwords do not match. Please try again.")
        else:
            try:
                reset_client = get_authenticated_client()
                if reset_client is None:
                    raise RuntimeError("Your recovery session has expired. Request a new link.")

                reset_client.auth.update_user({"password": new_password})
                try:
                    reset_client.auth.sign_out()
                except Exception:
                    pass

                st.session_state.access_token = None
                st.session_state.refresh_token = None
                st.session_state.recovery_mode = False
                st.session_state.recovery_link_error = None
                st.session_state.password_reset_success = True
                st.rerun()
            except Exception as error:
                st.error(f"Could not update password: {error}")

    st.stop()


# =====================================================
# ACCOUNT
# =====================================================

client = get_authenticated_client()

with st.sidebar:
    st.title("👤 Your Account")
    st.divider()

    if client:
        try:
            user = client.auth.get_user().user
            st.success(f"Logged in: {user.email}")
            if st.button("🚪 Log Out", use_container_width=True):
                client.auth.sign_out()
                st.session_state.access_token = None
                st.session_state.refresh_token = None
                st.session_state.recovery_mode = False
                st.rerun()
        except Exception:
            st.session_state.access_token = None
            st.session_state.refresh_token = None
            st.rerun()
    else:
        account_option = st.radio(
            "Choose account option",
            ["👤 Guest", "🔐 Login", "✨ Register", "🔑 Forgot Password"]
        )

        if account_option == "👤 Guest":
            st.info("You can analyse photos without an account.")

        elif account_option == "🔐 Login":
            st.subheader("Welcome Back")
            with st.form("login_form"):
                email = st.text_input("Email", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Login", use_container_width=True)

            if submitted:
                try:
                    auth_client = new_supabase_client()
                    response = auth_client.auth.sign_in_with_password({
                        "email": email,
                        "password": password
                    })
                    st.session_state.access_token = response.session.access_token
                    st.session_state.refresh_token = response.session.refresh_token
                    st.rerun()
                except Exception as error:
                    st.error(f"Login failed: {error}")

        elif account_option == "✨ Register":
            st.subheader("Create Your Account")
            with st.form("register_form"):
                email = st.text_input("Email", key="register_email")
                password = st.text_input("Password", type="password", key="register_password")
                submitted = st.form_submit_button("Create Account", use_container_width=True)

            if submitted:
                try:
                    auth_client = new_supabase_client()
                    response = auth_client.auth.sign_up({
                        "email": email,
                        "password": password
                    })
                    if response.session:
                        st.session_state.access_token = response.session.access_token
                        st.session_state.refresh_token = response.session.refresh_token
                        st.rerun()
                    else:
                        st.success("Account created! Check your email to confirm it.")
                except Exception as error:
                    st.error(f"Registration failed: {error}")

        elif account_option == "🔑 Forgot Password":
            st.subheader("Reset Your Password")
            st.caption("We'll send a password recovery link to your email address.")
            with st.form("forgot_password_form"):
                recovery_email = st.text_input("Your account email", key="recovery_email")
                submitted = st.form_submit_button("Send Recovery Link", use_container_width=True)

            if submitted:
                if not recovery_email.strip():
                    st.error("Please enter your email address.")
                else:
                    try:
                        recovery_id = uuid.uuid4().hex
                        recovery_redirect_url = (
                            f"{APP_REDIRECT_URL.rstrip('/')}?recovery_id={recovery_id}"
                        )
                        auth_client = new_supabase_client(recovery_id)
                        auth_client.auth.reset_password_for_email(
                            recovery_email.strip(),
                            options={"redirect_to": recovery_redirect_url}
                        )
                        st.success(
                            "If an account exists for that email, a password recovery link has been sent. "
                            "Check your inbox and spam folder."
                        )
                    except Exception as error:
                        st.error(f"Could not send recovery email: {error}")


# =====================================================
# UPLOAD PHOTOS
# =====================================================

st.header("📸 Analyse Your Clothing")
st.write("Upload one photo or select multiple clothing photos.")

uploaded_files = st.file_uploader(
    "Choose your clothing photos",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)

if uploaded_files:
    st.info(f"📁 {len(uploaded_files)} photo(s) selected.")


# =====================================================
# ANALYSE PHOTOS
# =====================================================

if st.button("✨ Analyse All Photos", type="primary", use_container_width=True):
    if not uploaded_files:
        st.warning("Please upload some photos first.")
    else:
        progress = st.progress(0)
        total = len(uploaded_files)

        for position, uploaded_file in enumerate(uploaded_files, 1):
            try:
                image = Image.open(uploaded_file).convert("RGB")
                predictions = analyse_image(image)
                st.divider()
                st.subheader(f"🔍 Results: {uploaded_file.name}")
                left, right = st.columns([1, 2])

                with left:
                    st.image(image, use_container_width=True)

                with right:
                    for rank, item in enumerate(predictions, 1):
                        st.markdown(f"**{rank}. {item['label']}**")
                        st.progress(min(max(item["confidence"] / 100, 0), 1))
                        st.caption(f"{item['confidence']:.2f}% confidence")

                if client:
                    user = client.auth.get_user().user
                    save_history(client, user.id, uploaded_file, predictions)
                    st.success("Saved to your private history.")
                else:
                    st.info("Guest prediction: this result has not been saved.")

            except Exception as error:
                st.error(f"Could not analyse {uploaded_file.name}: {error}")

            progress.progress(position / total)

        st.success(f"Finished analysing {total} photo(s)!")


# =====================================================
# PREDICTION HISTORY
# =====================================================

st.divider()
st.header("📚 Your Prediction History")
client = get_authenticated_client()

if client:
    try:
        user = client.auth.get_user().user
        history = (
            client.table("prediction_history")
            .select("*")
            .eq("user_id", user.id)
            .order("created_at", desc=True)
            .execute()
        )

        if not history.data:
            st.info("You haven't saved any predictions yet.")
        else:
            st.write(f"Total saved predictions: {len(history.data)}")
            for entry in history.data:
                with st.expander(f"📷 {entry['filename']}"):
                    image_bytes = (
                        client.storage
                        .from_("clothing-photos")
                        .download(entry["image_path"])
                    )
                    st.image(image_bytes, width=350)

                    for rank, item in enumerate(entry["predictions"], 1):
                        st.write(
                            f"{rank}. **{item['label']}** — "
                            f"{item['confidence']:.2f}%"
                        )

                    if st.button("🗑️ Delete this entry", key=f"delete_{entry['id']}"):
                        client.table("prediction_history").delete().eq(
                            "id", entry["id"]
                        ).eq("user_id", user.id).execute()
                        client.storage.from_("clothing-photos").remove([entry["image_path"]])
                        st.success("History entry deleted.")
                        st.rerun()

    except Exception as error:
        st.error(f"Could not load history: {error}")
else:
    st.info(
        "🔐 Log in or register to save and view "
        "your private prediction history."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()
st.markdown("""
<div class="footer">
    👕 AI Clothing Recognizer
    <br>
    Powered by Python, TensorFlow, Streamlit and Supabase.
</div>
""", unsafe_allow_html=True)
