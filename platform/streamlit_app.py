
from __future__ import annotations

import re
import sys
import unicodedata
from html import escape
import tempfile
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from object_counter.detection import load_detector, detect

st.set_page_config(
    page_title="Smart Checkout AI",
    page_icon="🛒",
    layout="wide"
)

THRESHOLD = 0.7
VIDEO_STRIDE = 15
MAX_FRAMES = 100


# --------------------------------------------------
# CHARGEMENT DU MODELE A LA DEMANDE
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def detector():
    return load_detector(ROOT)


def get_detector():
    """Charge Faster R-CNN uniquement lors de la première analyse."""
    try:
        with st.spinner("Préparation du système de détection..."):
            model, device, status = detector()

        return model, device

    except Exception as exc:
        st.error(f"Impossible de charger le système de détection : {exc}")
        return None, None


# --------------------------------------------------
# TRACKER VIDEO
# --------------------------------------------------

class SimpleObjectTracker:

    def __init__(self, max_distance=90, max_age=8):
        self.max_distance = max_distance
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}
        self.counts = Counter()

    def update(self, detections, frame_no):
        unmatched = set(self.tracks)

        for det in detections:
            x1, y1, x2, y2 = det.box

            center = (
                (x1 + x2) // 2,
                (y1 + y2) // 2
            )

            best_id = None
            best_dist = self.max_distance

            for track_id in list(unmatched):
                name, old_center, last_frame = self.tracks[track_id]

                if name != det.name:
                    continue

                if frame_no - last_frame > self.max_age:
                    continue

                dist = (
                    (center[0] - old_center[0]) ** 2
                    + (center[1] - old_center[1]) ** 2
                ) ** 0.5

                if dist < best_dist:
                    best_dist = dist
                    best_id = track_id

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.counts[det.name] += 1

            else:
                unmatched.discard(best_id)

            self.tracks[best_id] = (
                det.name,
                center,
                frame_no
            )

        self.tracks = {
            track_id: value
            for track_id, value in self.tracks.items()
            if frame_no - value[2] <= self.max_age
        }

        return dict(self.counts)


# --------------------------------------------------
# CATALOGUE
# --------------------------------------------------

@st.cache_data
def load_catalog():
    path = ROOT / "configs" / "prices.csv"

    catalog = pd.read_csv(path)

    required_columns = {
        "class_name",
        "product_name",
        "unit_price_mad"
    }

    missing = required_columns - set(catalog.columns)

    if missing:
        raise ValueError(
            "Colonnes manquantes dans prices.csv : "
            + ", ".join(sorted(missing))
        )

    catalog["unit_price_mad"] = pd.to_numeric(
        catalog["unit_price_mad"],
        errors="coerce"
    )

    return catalog


try:
    catalog = load_catalog()

except Exception as exc:
    st.error(f"Impossible de charger le catalogue : {exc}")
    st.stop()


# --------------------------------------------------
# GESTION DU PANIER
# --------------------------------------------------

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "video_counts" not in st.session_state:
    st.session_state.video_counts = {}

if "video_analyzed" not in st.session_state:
    st.session_state.video_analyzed = False


def valid_catalog_classes(catalog):

    valid = catalog[
        catalog["unit_price_mad"].notna()
        & (catalog["unit_price_mad"] > 0)
    ]

    return set(valid["class_name"].astype(str))


def add_counts_to_cart(counts, catalog):

    valid_classes = valid_catalog_classes(catalog)

    for name, quantity in counts.items():

        if name in valid_classes and int(quantity) > 0:

            st.session_state.cart[name] = (
                st.session_state.cart.get(name, 0)
                + int(quantity)
            )


def cart_table(counts, catalog):

    lookup = {
        str(row.class_name): row
        for row in catalog.itertuples()
        if pd.notna(row.unit_price_mad)
        and float(row.unit_price_mad) > 0
    }

    rows = []

    for name, quantity in counts.items():

        item = lookup.get(str(name))

        if item is None:
            continue

        quantity = int(quantity)

        if quantity <= 0:
            continue

        unit_price = float(item.unit_price_mad)

        rows.append({
            "Produit": item.product_name,
            "Quantité": quantity,
            "Prix unitaire (MAD)": unit_price,
            "Sous-total (MAD)": unit_price * quantity
        })

    return pd.DataFrame(
        rows,
        columns=[
            "Produit",
            "Quantité",
            "Prix unitaire (MAD)",
            "Sous-total (MAD)"
        ]
    )


def clean(name):
    """Retire les mentions techniques entre parenthèses des noms produits."""
    return re.sub(r"\s*\(.*?\)", "", str(name)).strip()


def annotate(image, found):
    """Encadre uniquement les produits facturables, avec leur nom."""
    priced = catalog[catalog["unit_price_mad"] > 0]
    names = dict(zip(priced["class_name"], priced["product_name"]))
    out = image.copy()
    size = max(out.shape[:2]) / 1000
    line = max(2, int(3 * size))
    for d in found:
        if d.name not in names:
            continue
        x1, y1, x2, y2 = d.box
        # OpenCV ne sait pas afficher les accents
        label = unicodedata.normalize("NFKD", clean(names[d.name])).encode("ascii", "ignore").decode()
        label = f"{label} {d.score:.0%}"
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 0.7 * size)
        (w, h), _ = cv2.getTextSize(label, font, scale, line // 2 + 1)
        top = max(y1, h + 12)
        cv2.rectangle(out, (x1, y1), (x2, y2), (69, 140, 20), line)
        cv2.rectangle(out, (x1, top - h - 12), (x1 + w + 10, top), (69, 140, 20), -1)
        cv2.putText(out, label, (x1 + 5, top - 6), font, scale, (255, 255, 255), line // 2 + 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def show_cart(counts, catalog):
    table = cart_table(counts, catalog)
    if table.empty:
        st.info("Aucun produit à facturer pour le moment.")
        return
    rows = "".join(
        f'<div class="row"><span>{escape(clean(r[0]))}<small>{r[1]} × {r[2]:.2f}</small></span>'
        f'<b>{r[3]:,.2f}</b></div>'
        for r in table.itertuples(index=False)
    )
    total = table["Sous-total (MAD)"].sum()
    st.markdown(
        f'<div class="ticket"><h4>Ticket de caisse</h4>{rows}'
        f'<div class="row total"><span>Total à payer</span><b>{total:,.2f} MAD</b></div></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# INTERFACE
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&display=swap');
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) { font-family: 'Manrope', sans-serif; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
#MainMenu, footer, [data-testid="stDecoration"] { display: none; }
.block-container { max-width: 1100px; padding-top: 3.5rem; }
.hero { background: #0E3B2E; color: #fff; padding: 2rem 2.25rem; border-radius: 16px; margin-bottom: 1rem; }
.hero h1 { color: #fff; font-size: 2.4rem; font-weight: 800; padding: 0 0 .4rem; }
.hero p { margin: 0; color: #CDE5DA; font-size: 1.05rem; }
.ticket { background: #fff; color: #17211C; border: 1px solid #DCE5E0; border-top: 6px solid #148C45;
          border-radius: 8px; padding: 1.25rem 1.5rem; margin-bottom: 1rem; }
.ticket h4 { color: #17211C; padding: 0 0 .5rem; }
.row { display: flex; justify-content: space-between; align-items: center; padding: .6rem 0;
       border-bottom: 1px dashed #C9D5CF; font-variant-numeric: tabular-nums; }
.row small { display: block; color: #61716A; }
.row.total { border: 0; font-size: 1.3rem; font-weight: 800; padding-top: 1rem; }
</style>
<div class="hero">
  <h1>Smart Checkout AI</h1>
  <p>Montrez vos produits à la caméra : ils sont reconnus, comptés et facturés.</p>
</div>
""", unsafe_allow_html=True)


tabs = st.tabs([
    "Image",
    "Vidéo",
    "Panier",
    "Catalogue"
])


# ==================================================
# IMAGE
# ==================================================

with tabs[0]:

    st.subheader("Analyser une image")

    upload = st.file_uploader(
        "Dépose une image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image_upload"
    )

    if upload is not None:

        raw = np.frombuffer(
            upload.getvalue(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            raw,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Format image illisible.")

        else:

            if st.session_state.get("image_id") != upload.file_id:
                st.session_state.image_id = upload.file_id
                st.session_state.pop("image_counts", None)
                st.session_state.pop("annotated", None)

            left, right = st.columns([3, 2], gap="large")

            left.image(
                st.session_state.get("annotated", cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
                width="stretch"
            )

            if st.button(
                "Analyser l'image",
                type="primary",
                key="analyze_image"
            ):

                model, device = get_detector()

                if model is not None:

                    with st.spinner("Analyse de l'image en cours..."):

                        found = detect(
                            model,
                            device,
                            image,
                            THRESHOLD
                        )

                    counts = dict(
                        Counter(
                            detection.name
                            for detection in found
                        )
                    )

                    st.session_state.image_counts = counts
                    st.session_state.annotated = annotate(image, found)

                    st.rerun()

            if "image_counts" in st.session_state:

                counts = st.session_state.image_counts

                with right:
                    show_cart(counts, catalog)

                    table = cart_table(counts, catalog)

                    if not table.empty:

                        if st.button(
                            "Ajouter les produits au panier",
                            type="primary",
                            key="add_image_cart"
                        ):

                            add_counts_to_cart(counts, catalog)

                            st.success("Produits ajoutés au panier.")


# ==================================================
# VIDEO
# ==================================================

with tabs[1]:

    st.subheader("Analyser une vidéo")

    video = st.file_uploader(
        "Importer une vidéo",
        type=["mp4", "mov", "avi", "mkv", "m4v"],
        key="video_upload"
    )

    if video is not None:

        if st.button(
            "Lancer l'analyse vidéo",
            type="primary",
            key="run_video_analysis"
        ):

            st.session_state.video_counts = {}
            st.session_state.video_analyzed = False

            model, device = get_detector()

            if model is not None:

                suffix = Path(video.name).suffix or ".mp4"
                temp = None

                try:

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as file:

                        file.write(video.getbuffer())
                        temp = Path(file.name)

                    cap = cv2.VideoCapture(str(temp))

                    if not cap.isOpened():

                        st.error("Impossible d'ouvrir cette vidéo.")

                    else:

                        total = int(
                            cap.get(cv2.CAP_PROP_FRAME_COUNT)
                        )

                        tracker = SimpleObjectTracker()
                        counts = Counter()
                        processed = 0
                        elapsed = 0.0

                        progress = st.progress(0)
                        status = st.empty()
                        preview = st.empty()

                        try:

                            index = 0

                            while (
                                index < total
                                and processed < MAX_FRAMES
                            ):

                                ok, frame = cap.read()

                                if not ok:
                                    break

                                if index % VIDEO_STRIDE == 0:

                                    start = time.perf_counter()

                                    found = detect(
                                        model,
                                        device,
                                        frame,
                                        THRESHOLD
                                    )

                                    elapsed += (
                                        time.perf_counter() - start
                                    )

                                    counts = Counter(
                                        tracker.update(found, index)
                                    )

                                    processed += 1

                                    preview.image(annotate(frame, found), width=640)

                                    progress.progress(
                                        min(
                                            processed / max(1, min(MAX_FRAMES, -(-total // VIDEO_STRIDE))),
                                            1.0
                                        )
                                    )

                                    status.write(
                                        f"Analyse en cours : {processed} image(s)"
                                    )

                                index += 1

                        finally:

                            cap.release()

                        st.session_state.video_counts = dict(counts)
                        st.session_state.video_analyzed = True

                        progress.progress(1.0)

                        status.success("Analyse terminée.")

                except Exception as exc:

                    st.error(
                        f"Erreur pendant l'analyse vidéo : {exc}"
                    )

                finally:

                    if temp is not None and temp.exists():
                        temp.unlink(missing_ok=True)

    if st.session_state.video_analyzed:

        st.divider()

        st.subheader("Résultat de la vidéo")

        video_counts = st.session_state.video_counts

        show_cart(video_counts, catalog)

        table = cart_table(video_counts, catalog)

        if not table.empty:

            if st.button(
                "Ajouter les produits au panier",
                type="primary",
                key="add_video_cart"
            ):

                add_counts_to_cart(video_counts, catalog)

                st.success("Produits ajoutés au panier.")


# ==================================================
# PANIER
# ==================================================

with tabs[2]:

    st.subheader("Récapitulatif du panier")

    show_cart(
        st.session_state.cart,
        catalog
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Vider le panier",
            key="clear_cart"
        ):

            st.session_state.cart = {}

            st.rerun()

    with col2:

        table = cart_table(
            st.session_state.cart,
            catalog
        )

        st.download_button(
            "Exporter le ticket CSV",
            table.to_csv(index=False).encode("utf-8-sig"),
            "ticket_smart_checkout.csv",
            "text/csv",
            disabled=table.empty
        )


# ==================================================
# CATALOGUE
# ==================================================

with tabs[3]:

    st.subheader("Catalogue et prix")

    display_catalog = catalog[
        catalog["unit_price_mad"].notna()
        & (catalog["unit_price_mad"] > 0)
    ][
        ["product_name", "unit_price_mad"]
    ].rename(columns={
        "product_name": "Produit",
        "unit_price_mad": "Prix (MAD)"
    })

    display_catalog["Produit"] = display_catalog["Produit"].map(clean)
    st.caption("Prix de démonstration.")

    st.dataframe(
        display_catalog,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Télécharger le catalogue CSV",
        display_catalog.to_csv(index=False).encode("utf-8-sig"),
        "catalogue_prix.csv",
        "text/csv"
    )
