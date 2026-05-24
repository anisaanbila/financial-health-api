import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai


load_dotenv()


@tf.keras.utils.register_keras_serializable(package='Custom')
class FinancialFeatureGate(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(FinancialFeatureGate, self).__init__(**kwargs)

    def build(self, input_shape):
        self.gate = self.add_weight(
            name='feature_gate',
            shape=(input_shape[-1],),
            initializer='ones',
            trainable=True
        )

    def call(self, inputs):
        return inputs * self.gate

    def get_config(self):
        config = super(FinancialFeatureGate, self).get_config()
        return config


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    'artifacts',
    'final_financial_health_classifier.keras'
)

SCALER_PATH = os.path.join(
    PROJECT_DIR,
    'artifacts',
    'financial_health_scaler.pkl'
)

LABEL_MAPPING_PATH = os.path.join(
    PROJECT_DIR,
    'artifacts',
    'cluster_to_label.pkl'
)


try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            'FinancialFeatureGate': FinancialFeatureGate
        }
    )

    scaler = joblib.load(SCALER_PATH)
    cluster_to_label = joblib.load(LABEL_MAPPING_PATH)

except Exception as error:
    raise RuntimeError(f'Gagal memuat artifact model: {error}')


gemini_api_key = os.getenv('GEMINI_API_KEY')

client = None

if gemini_api_key:
    client = genai.Client(api_key=gemini_api_key)


app = FastAPI(
    title='Financial Health Prediction API',
    description='REST API untuk memprediksi kesehatan finansial bulanan pengguna.',
    version='1.0.0'
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*']
)


class FinancialHealthRequest(BaseModel):
    user_id: str = Field(..., example='user_001')
    month: int = Field(..., ge=1, le=12, example=6)
    year: int = Field(..., ge=2000, example=2026)

    income: float = Field(..., gt=0, example=5000000)

    rent: float = Field(..., ge=0, example=800000)
    loan_repayment: float = Field(..., ge=0, example=500000)
    insurance: float = Field(..., ge=0, example=200000)
    groceries: float = Field(..., ge=0, example=1200000)
    transport: float = Field(..., ge=0, example=400000)
    eating_out: float = Field(..., ge=0, example=300000)
    entertainment: float = Field(..., ge=0, example=250000)
    utilities: float = Field(..., ge=0, example=300000)
    healthcare: float = Field(..., ge=0, example=150000)
    education: float = Field(..., ge=0, example=0)
    miscellaneous: float = Field(..., ge=0, example=200000)


def calculate_financial_features(data: FinancialHealthRequest):
    total_expense = (
        data.rent +
        data.loan_repayment +
        data.insurance +
        data.groceries +
        data.transport +
        data.eating_out +
        data.entertainment +
        data.utilities +
        data.healthcare +
        data.education +
        data.miscellaneous
    )

    essential_expense = (
        data.rent +
        data.loan_repayment +
        data.insurance +
        data.groceries +
        data.utilities +
        data.healthcare
    )

    discretionary_spending = (
        data.eating_out +
        data.entertainment +
        data.miscellaneous
    )

    expense_to_income_ratio = total_expense / data.income
    essential_ratio = essential_expense / data.income
    disposable_income_ratio = (data.income - total_expense) / data.income
    loan_to_income_ratio = data.loan_repayment / data.income
    discretionary_ratio = discretionary_spending / data.income

    feature_data = pd.DataFrame([{
        'Expense_to_Income_Ratio': expense_to_income_ratio,
        'Essential_Ratio': essential_ratio,
        'Disposable_Income_Ratio': disposable_income_ratio,
        'Loan_to_Income_Ratio': loan_to_income_ratio,
        'Discretionary_Ratio': discretionary_ratio
    }])

    ratios = {
        'expense_to_income_ratio': expense_to_income_ratio,
        'essential_ratio': essential_ratio,
        'disposable_income_ratio': disposable_income_ratio,
        'loan_to_income_ratio': loan_to_income_ratio,
        'discretionary_ratio': discretionary_ratio
    }

    summary = {
        'income': data.income,
        'total_expense': total_expense,
        'disposable_income': data.income - total_expense,
        'essential_expense': essential_expense,
        'discretionary_spending': discretionary_spending
    }

    return feature_data, ratios, summary


def predict_with_model(feature_data: pd.DataFrame):
    input_scaled = scaler.transform(feature_data).astype(np.float32)

    pred_probabilities = model.predict(input_scaled, verbose=0)

    pred_class = int(np.argmax(pred_probabilities, axis=1)[0])
    pred_label = cluster_to_label[pred_class]
    confidence = float(np.max(pred_probabilities))

    probabilities = {
        cluster_to_label[i]: float(pred_probabilities[0][i])
        for i in range(len(cluster_to_label))
    }

    return pred_class, pred_label, confidence, probabilities


def generate_fallback_recommendation(prediction_label: str):
    if prediction_label == 'Financially Healthy':
        return (
            'Kondisi finansial Anda tergolong sehat. Pengeluaran masih terkendali '
            'dan sisa pendapatan cukup baik. Pertahankan pola ini dan pertimbangkan '
            'untuk meningkatkan alokasi tabungan.'
        )

    if prediction_label == 'Moderate':
        return (
            'Kondisi finansial Anda berada pada kategori sedang. Keuangan masih cukup aman, '
            'tetapi pengeluaran perlu mulai dikontrol agar tidak mendekati total pendapatan. '
            'Perhatikan kembali pengeluaran non-esensial.'
        )

    if prediction_label == 'At Risk':
        return (
            'Kondisi finansial Anda berada pada kategori berisiko. Sebagian besar pendapatan '
            'telah digunakan untuk pengeluaran. Prioritaskan kebutuhan utama, evaluasi cicilan, '
            'dan kurangi pengeluaran non-esensial.'
        )

    return 'Rekomendasi belum tersedia untuk kategori ini.'


def generate_ai_recommendation(
    prediction_label: str,
    confidence: float,
    ratios: dict,
    summary: dict
):
    if client is None:
        return generate_fallback_recommendation(prediction_label), 'fallback_no_gemini_api_key'

    label_meaning = {
        'Financially Healthy': (
            'kondisi keuangan tergolong sehat, karena pengeluaran masih terkendali '
            'dan masih ada ruang yang cukup untuk menyisihkan dana'
        ),
        'Moderate': (
            'kondisi keuangan masih cukup aman, tetapi perlu mulai diperhatikan '
            'karena sebagian pendapatan sudah banyak digunakan untuk pengeluaran'
        ),
        'At Risk': (
            'kondisi keuangan sedang berada dalam zona rawan, karena pengeluaran '
            'sudah mengambil porsi besar dari pendapatan dan sisa dana bulanan relatif terbatas'
        )
    }

    label_description = label_meaning.get(
        prediction_label,
        'kondisi keuangan perlu dievaluasi berdasarkan pola pemasukan dan pengeluaran bulan ini'
    )

    prompt = f"""
Kamu adalah asisten finansial untuk aplikasi pencatatan keuangan pribadi.

Tugasmu adalah membuat rekomendasi finansial bulanan yang informatif, natural, dan mudah dipahami oleh pengguna umum.

Hasil prediksi model:
- Label internal model: {prediction_label}
- Arti label: {label_description}
- Confidence model: {confidence:.2f}

Ringkasan nominal bulanan:
- Income: Rp{summary['income']:,.0f}
- Total pengeluaran: Rp{summary['total_expense']:,.0f}
- Sisa income: Rp{summary['disposable_income']:,.0f}
- Pengeluaran esensial: Rp{summary['essential_expense']:,.0f}
- Pengeluaran gaya hidup/non-esensial: Rp{summary['discretionary_spending']:,.0f}

Rasio finansial:
- Rasio total pengeluaran terhadap income: {ratios['expense_to_income_ratio']:.2f}
- Rasio pengeluaran esensial terhadap income: {ratios['essential_ratio']:.2f}
- Rasio sisa income terhadap income: {ratios['disposable_income_ratio']:.2f}
- Rasio cicilan terhadap income: {ratios['loan_to_income_ratio']:.2f}
- Rasio pengeluaran gaya hidup terhadap income: {ratios['discretionary_ratio']:.2f}

Instruksi penulisan:
- Tulis dalam Bahasa Indonesia.
- Buat 3 kalimat saja.
- Jangan menyebut label mentah seperti "At Risk", "Moderate", atau "Financially Healthy".
- Jelaskan arti kondisi keuangan user dengan bahasa natural.
- Sebutkan penyebab utama kondisi tersebut berdasarkan rasio atau ringkasan data.
- Berikan saran yang praktis dan realistis untuk bulan berikutnya.
- Jangan terdengar menghakimi atau menakut-nakuti.
- Jangan memberi saran investasi ekstrem, pinjaman baru, atau keputusan finansial berisiko.
- Jangan terlalu banyak menyebut angka; cukup gunakan angka yang paling penting jika relevan.
- Gunakan nada profesional, empatik, dan aplikatif.
- Jangan membuka dengan "Prediksi menunjukkan".
- Jangan menggunakan kata "mari kita".
- Jangan mengubah hasil prediksi model.
"""

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )

        recommendation = response.text.strip()

        if not recommendation:
            return generate_fallback_recommendation(prediction_label), 'fallback_empty_gemini_response'

        return recommendation, 'generative_ai_gemini'

    except Exception as error:
        return generate_fallback_recommendation(prediction_label), f'fallback_gemini_error: {str(error)}'
        

@app.get('/')
def root():
    return {
        'status': 'success',
        'message': 'Financial Health Prediction API is running.'
    }


@app.get('/health')
def health_check():
    return {
        'status': 'success',
        'message': 'API and model are ready.'
    }


@app.post('/predict-financial-health')
def predict_financial_health(data: FinancialHealthRequest):
    try:
        feature_data, ratios, summary = calculate_financial_features(data)

        pred_class, pred_label, confidence, probabilities = predict_with_model(
            feature_data
        )

        recommendation, recommendation_source = generate_ai_recommendation(
            prediction_label=pred_label,
            confidence=confidence,
            ratios=ratios,
            summary=summary
        )

        return {
            'status': 'success',
            'user_id': data.user_id,
            'month': data.month,
            'year': data.year,
            'prediction': {
                'class_id': pred_class,
                'label': pred_label,
                'confidence': confidence
            },
            'probabilities': probabilities,
            'ratios': ratios,
            'summary': summary,
            'recommendation': recommendation,
            'recommendation_source': recommendation_source
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f'Terjadi kesalahan saat melakukan prediksi: {str(error)}'
        )
