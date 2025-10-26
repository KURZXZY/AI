from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import requests
from google import genai
from google.genai.errors import APIError 

app = Flask(__name__)

# ==== Inisialisasi Gemini API ====
try:
    # Klien akan otomatis mengambil API Key dari environment variable GEMINI_API_KEY
    gemini_client = genai.Client()
    GEMINI_ENABLED = True
    print("Gemini API Client initialized successfully.")
except Exception as e:
    # Jika API key tidak ditemukan atau error lainnya
    print(f"Failed to initialize Gemini Client: {e}")
    GEMINI_ENABLED = False


# ==== Load dataset ====
excel_file = "dataset.xlsx"

if not os.path.exists(excel_file):
    raise FileNotFoundError(f"File {excel_file} tidak ditemukan! Pastikan berada di folder yang sama dengan app.py")

# Baca Excel
df = pd.read_excel(excel_file)

# Bersihkan nama kolom dan rename
df.columns = df.columns.str.strip()
df.rename(columns={'Gejala': 'gejala', 'Nama_Penyakit': 'penyakit'}, inplace=True)

# ==== TF-IDF Vectorizer ====
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['gejala'])

# ==== Fungsi prediksi penyakit TF-IDF (Versi yang Dipertahankan) ====
def predict_disease_tfidf(user_input):
    """Melakukan prediksi awal menggunakan TF-IDF."""
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, tfidf_matrix)
    idx = similarity.argmax()
    score = similarity[0, idx]
    
    # Mengembalikan nama penyakit dan skor
    if score > 0.2:
        penyakit = df.iloc[idx]['penyakit']
        return penyakit, score
    else:
        return None, score

# ==== Fungsi Verifikasi dengan Gemini ====
def verify_with_gemini(gejala, predicted_disease):
    """Menggunakan Gemini untuk memverifikasi dan memperkaya hasil."""
    
    prompt = (
        f"Sebagai asisten informasi kesehatan, tolong verifikasi hasil prediksi ini. "
        f"Gejala yang disebutkan pengguna adalah: '{gejala}'. "
        f"Hasil prediksi awal adalah '{predicted_disease}'. "
        f"Berikan respons yang terstruktur: "
        f"1. Konfirmasi kecocokan antara gejala dan penyakit. "
        f"2. Berikan deskripsi singkat tentang penyakit tersebut. "
        f"3. Tambahkan Peringatan (DISCLAIMER) bahwa ini BUKAN diagnosis medis dan harus dikonsultasikan dengan dokter."
        f"Jawab dalam Bahasa Indonesia dan format yang mudah dibaca."
    )
    
    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        return response.text
    except APIError as e:
        print(f"Gemini API Error: {e}")
        return "Terjadi masalah saat berkomunikasi dengan layanan verifikasi. Coba lagi nanti."
    except Exception as e:
        print(f"General Error during Gemini call: {e}")
        return "Terjadi kesalahan yang tidak terduga dalam verifikasi."

# ==== Routes Flask (Versi Gabungan) ====
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.form.get("message", "")
    
    # 1. Prediksi Awal dengan TF-IDF
    penyakit_tfidf, score = predict_disease_tfidf(user_input)
    
    final_response = ""
    
    if penyakit_tfidf and GEMINI_ENABLED:
        # 2. Verifikasi dan Perkaya dengan Gemini
        print(f"TFIDF Score: {score:.4f}. Meminta verifikasi Gemini untuk: {penyakit_tfidf}")
        gemini_result = verify_with_gemini(user_input, penyakit_tfidf)
        
        # Gabungkan hasil (menggunakan respons kaya dari Gemini)
        final_response = f"**Prediksi Awal (TF-IDF):** {penyakit_tfidf}\n\n**Hasil Verifikasi/Informasi Lanjutan dari AI:**\n{gemini_result}"
        
    elif penyakit_tfidf and not GEMINI_ENABLED:
        # 3. Hanya gunakan TF-IDF jika Gemini tidak aktif
        final_response = f"**Berdasarkan analisis gejala:** kemungkinan penyakitnya adalah: **{penyakit_tfidf}** (Akurasi Model: {score*100:.2f}%)"
        final_response += "\n\n*Peringatan: Verifikasi AI tambahan tidak dapat dilakukan karena Gemini API tidak aktif. Segera hubungi dokter.*"
        
    else:
        # 4. Jika skor TF-IDF terlalu rendah
        final_response = "Maaf, saya tidak bisa mengenali penyakit dari gejala tersebut. Mohon berikan gejala yang lebih spesifik."

    # Mengembalikan respons JSON
    return jsonify({"response": final_response})

# ==== Jalankan Flask ====
if __name__ == "__main__":
    print("Starting Flask chatbot...")
    app.run(debug=True)