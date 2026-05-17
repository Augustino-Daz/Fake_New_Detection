import streamlit as st
import pandas as pd
import re
import nltk
import joblib
import matplotlib.pyplot as plt
import shap
import lime
import requests
import streamlit.components.v1 as components
from lime.lime_text import LimeTextExplainer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# --- CẤU HÌNH ---
nltk.download('punkt')
nltk.download('stopwords')
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Cấu hình Google API (Thay mã của bạn vào đây)
GOOGLE_API_KEY = "AIzaSyAiGprHJYSfJvXr6jHx3KQ16x6VPtk8UCY"
GOOGLE_CX = "f6fa176220e864273"

# --- HÀM HỖ TRỢ ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = word_tokenize(text)
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

def get_google_results(query):
    url = "https://www.googleapis.com/customsearch/v1"
    params = {'key': GOOGLE_API_KEY, 'cx': GOOGLE_CX, 'q': query, 'num': 3}
    try:
        response = requests.get(url, params=params)
        return response.json().get('items', [])
    except:
        return []

# --- GIAO DIỆN ---
st.set_page_config(page_title="Fake News Analysis Pro", layout="wide")
st.title("📰 Hệ thống Phân tích Tin giả Chuyên sâu")

# Sidebar - Huấn luyện
with st.sidebar:
    st.header("⚙️ Cài đặt hệ thống")
    if st.button("Huấn luyện lại Mô hình"):
        try:
            with st.spinner("Đang huấn luyện..."):
                fake = pd.read_csv("Fake.csv")
                real = pd.read_csv("True.csv")
                fake["label"], real["label"] = 1, 0
                df = pd.concat([fake, real], ignore_index=True).sample(5000)
                df["text_clean"] = df["text"].apply(preprocess_text)
                
                vectorizer = TfidfVectorizer(max_features=5000)
                X = vectorizer.fit_transform(df["text_clean"])
                model = LogisticRegression()
                model.fit(X, df["label"])
                
                joblib.dump(model, 'fake_news_model.pkl')
                joblib.dump(vectorizer, 'vectorizer.pkl')
                st.success("Đã cập nhật Model mới!")
        except Exception as e:
            st.error(f"Lỗi: {e}")

# --- PHẦN DỰ ĐOÁN & GIẢI THÍCH ---
user_input = st.text_area("Nhập nội dung tin tức (Tiếng Anh):", height=200)

if st.button("CHẠY PHÂN TÍCH TỔNG HỢP"):
    if user_input:
        try:
            # 1. Tải Model & Dự đoán
            model = joblib.load('fake_news_model.pkl')
            vectorizer = joblib.load('vectorizer.pkl')
            
            processed = preprocess_text(user_input)
            vec_input = vectorizer.transform([processed])
            prediction = model.predict(vec_input)[0]
            prob = model.predict_proba(vec_input)[0]

            # 2. Hiển thị Kết quả Tổng quan
            st.divider()
            if prediction == 1:
                st.error(f"🚨 KẾT QUẢ: TIN GIẢ (Độ tin cậy: {prob[1]*100:.2f}%)")
            else:
                st.success(f"✅ KẾT QUẢ: TIN THẬT (Độ tin cậy: {prob[0]*100:.2f}%)")

            # 3. CHIA TABS GIẢI THÍCH
            tab1, tab2, tab3 = st.tabs(["🔍 LIME (Từ ngữ)", "📊 SHAP (Trọng số)", "🌐 Google API (Sự thật)"])

            with tab1:
                st.write("### Tại sao AI dự đoán như vậy? (Giải thích theo từ)")
                explainer = LimeTextExplainer(class_names=['Real', 'Fake'])
                # Hàm predict cho LIME
                def predict_fn(texts):
                    return model.predict_proba(vectorizer.transform([preprocess_text(t) for t in texts]))
                
                exp = explainer.explain_instance(user_input, predict_fn, num_features=10)
                components.html(exp.as_html(), height=500, scrolling=True)

            with tab2:
                st.write("### Tầm quan trọng của các từ khóa (SHAP)")
                # Sử dụng explainer cho Linear Model
                explainer_shap = shap.Explainer(model, vectorizer.transform([processed]), 
                                                feature_names=vectorizer.get_feature_names_out())
                shap_values = explainer_shap(vectorizer.transform([processed]))
                
                fig, ax = plt.subplots()
                shap.plots.bar(shap_values[0], show=False)
                st.pyplot(fig)

            with tab3:
                st.write("### Kiểm chứng thực tế từ Google Search")
                results = get_google_results(user_input[:150])
                if results:
                    for item in results:
                        st.info(f"**{item['title']}**")
                        st.write(item['snippet'])
                        st.write(f"[Truy cập nguồn]({item['link']})")
                else:
                    st.warning("Không tìm thấy kết quả hoặc chưa cấu hình API Key.")

        except Exception as e:
            st.warning("Vui lòng nhấn 'Huấn luyện lại' ở Sidebar trước.")
            st.error(f"Chi tiết lỗi: {e}")
    else:
        st.info("Vui lòng nhập nội dung để phân tích.")