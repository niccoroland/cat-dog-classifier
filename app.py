import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Konfigurasi halaman
st.set_page_config(page_title="Klasifikasi Kucing & Anjing", page_icon="🐶🐱")

st.title("🐾 Klasifikasi Kucing dan Anjing 🐾")
st.write("Unggah gambar kucing atau anjing, dan AI akan memprediksinya!")

# Load model (gunakan cache agar tidak memuat model berulang kali saat halaman direfresh)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('model_kucing_anjing.h5')

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file 'model_kucing_anjing.h5' ada di folder yang sama. Error: {e}")
    st.stop()

# Buat uploader untuk mengunggah gambar
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Baca dan tampilkan gambar
    image = Image.open(uploaded_file)
    st.image(image, caption='Gambar yang diunggah', use_container_width=True)
    
    with st.spinner('Memproses prediksi...'):
        # Ubah ukuran agar sesuai dengan model (misal 150x150, sesuaikan dengan saat Anda training)
        image = image.resize((150, 150))
        
        # Konversi ke array
        img_array = tf.keras.utils.img_to_array(image)
        img_array = np.expand_dims(img_array, axis=0) # Bentuk batch (1, 150, 150, 3)

        # Lakukan prediksi
        prediksi = model.predict(img_array)
        
        # Tentukan hasil berdasarkan output model (binary klasifikasi)
        if prediksi[0][0] > 0.5:
            persentase = prediksi[0][0] * 100
            st.success(f"### Hasil Prediksi: ANJING 🐶")
            st.info(f"Tingkat Keyakinan: **{persentase:.2f}%**")
        else:
            persentase = (1 - prediksi[0][0]) * 100
            st.success(f"### Hasil Prediksi: KUCING 🐱")
            st.info(f"Tingkat Keyakinan: **{persentase:.2f}%**")
