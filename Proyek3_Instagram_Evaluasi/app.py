from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'data_instagram_bersih.csv'
STOPWORDS = set('yang dan di ke dari untuk dengan pada dalam ini itu atau juga akan telah sebagai oleh adalah agar saat dapat lebih tidak kami kita para kepada tentang melalui terhadap karena namun serta yuk hai halo'.split())

st.set_page_config(page_title='Evaluasi Analisis Instagram', page_icon='📊', layout='wide')

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'File data tidak ditemukan: {DATA_PATH}')
    df = pd.read_csv(DATA_PATH)
    required = {'akun', 'caption_bersih'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Kolom wajib tidak tersedia: {sorted(missing)}')
    df['caption_bersih'] = df['caption_bersih'].fillna('').astype(str)
    df = df[df['caption_bersih'].str.strip().ne('')].copy().reset_index(drop=True)
    return df

@st.cache_data(show_spinner=False)
def fit_model(texts, n_topics):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=3000, sublinear_tf=True)
    X = vectorizer.fit_transform(texts)
    if X.shape[1] < n_topics:
        raise ValueError('Jumlah fitur teks terlalu sedikit untuk jumlah topik yang dipilih.')
    model = NMF(n_components=n_topics, init='nndsvda', random_state=42, max_iter=600, solver='cd')
    W = model.fit_transform(X)
    H = model.components_
    terms = np.array(vectorizer.get_feature_names_out())
    top_terms = [terms[np.argsort(row)[::-1][:10]].tolist() for row in H]
    assigned = W.argmax(axis=1)
    confidence = W.max(axis=1)
    return X, W, H, top_terms, assigned, confidence, model.reconstruction_err_

def tokens(text):
    return [w for w in re.findall(r'(?u)\b[a-zA-Z][a-zA-Z0-9]{2,}\b', str(text).lower()) if w not in STOPWORDS and not w.isdigit()]

def topic_coherence_npmi(texts, top_terms, top_n=10):
    docs = [set(tokens(t)) for t in texts]
    n_docs = max(len(docs), 1)
    dfreq = {}
    pairfreq = {}
    for doc in docs:
        for w in doc:
            dfreq[w] = dfreq.get(w, 0) + 1
        present = sorted(doc)
        for i, a in enumerate(present):
            for b in present[i+1:]:
                pairfreq[(a,b)] = pairfreq.get((a,b), 0) + 1
    scores = []
    for words in top_terms:
        vals = []
        selected = [w for w in words[:top_n] if ' ' not in w and dfreq.get(w, 0) > 0]
        for i, a in enumerate(selected):
            for b in selected[i+1:]:
                pair = tuple(sorted((a,b)))
                co = pairfreq.get(pair, 0)
                if co == 0:
                    vals.append(-1.0)
                    continue
                pxy = co / n_docs
                px = dfreq[a] / n_docs
                py = dfreq[b] / n_docs
                pmi = np.log(pxy / (px * py))
                vals.append(pmi / (-np.log(pxy)) if pxy < 1 else 0.0)
        scores.append(float(np.mean(vals)) if vals else np.nan)
    return float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan

def evaluate_k(texts, ks):
    rows = []
    for k in ks:
        _, _, _, terms, _, _, error = fit_model(tuple(texts), int(k))
        flat = [w for topic in terms for w in topic[:10]]
        diversity = len(set(flat)) / len(flat) if flat else np.nan
        coherence = topic_coherence_npmi(texts, terms)
        rows.append({'Jumlah topik': k, 'Coherence NPMI': coherence, 'Topic diversity': diversity, 'Reconstruction error': error})
    return pd.DataFrame(rows)

try:
    df = load_data()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.title('Evaluasi Model Topik Instagram BRIN dan BRIDA')
st.caption('Pengembangan evaluasi TF-IDF + NMF pada 300 unggahan Instagram. Hasil evaluasi bersifat eksploratif dan tetap memerlukan pemeriksaan manusia.')

with st.sidebar:
    st.header('Pengaturan analisis')
    akun_options = ['Semua akun'] + sorted(df['akun'].dropna().unique().tolist())
    selected_account = st.selectbox('Filter akun', akun_options)
    selected_k = st.slider('Jumlah topik NMF', min_value=4, max_value=7, value=6)
    st.caption('Model menggunakan random_state=42 agar hasil dapat direproduksi.')

filtered = df.copy()
if selected_account != 'Semua akun':
    filtered = filtered[filtered['akun'] == selected_account].copy()
# Evaluasi model dilakukan pada korpus keseluruhan agar perbandingan K konsisten.
texts_all = df['caption_bersih'].tolist()
texts_filtered = filtered['caption_bersih'].tolist()

X, W, H, top_terms, assigned, confidence, recon_error = fit_model(tuple(texts_all), selected_k)
filtered_indices = filtered.index.to_numpy()
filtered = filtered.copy()
filtered['topik_model'] = assigned[filtered_indices] + 1
filtered['skor_dominansi'] = confidence[filtered_indices]

m1, m2, m3, m4 = st.columns(4)
m1.metric('Unggahan dianalisis', f'{len(df):,}')
m2.metric('Jumlah akun', df['akun'].nunique())
m3.metric('Topik terpilih', selected_k)
m4.metric('Reconstruction error', f'{recon_error:.2f}')

tab1, tab2, tab3 = st.tabs(['Evaluasi jumlah topik', 'Interpretasi topik', 'Validasi manual'])
with tab1:
    st.subheader('Perbandingan jumlah topik (K = 4–7)')
    with st.spinner('Menghitung metrik evaluasi untuk setiap nilai K...'):
        eval_df = evaluate_k(texts_all, [4,5,6,7])
    st.dataframe(eval_df.style.format({'Coherence NPMI':'{:.4f}','Topic diversity':'{:.3f}','Reconstruction error':'{:.3f}'}), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.line(eval_df, x='Jumlah topik', y='Coherence NPMI', markers=True, title='Coherence NPMI per jumlah topik'), use_container_width=True)
    with c2:
        st.plotly_chart(px.line(eval_df, x='Jumlah topik', y='Topic diversity', markers=True, title='Topic diversity per jumlah topik'), use_container_width=True)
    st.plotly_chart(px.line(eval_df, x='Jumlah topik', y='Reconstruction error', markers=True, title='Reconstruction error per jumlah topik'), use_container_width=True)
    st.info('Interpretasi: coherence yang lebih tinggi menunjukkan kata-kata dalam topik cenderung muncul bersama; diversity yang lebih tinggi menunjukkan kata kunci antartopik lebih beragam. Reconstruction error yang lebih rendah menunjukkan representasi matriks lebih baik, tetapi bukan bukti bahwa label topik sudah benar. Tidak ada satu metrik yang otomatis menentukan K terbaik.')
    st.download_button('Unduh hasil evaluasi K (CSV)', eval_df.to_csv(index=False).encode('utf-8-sig'), 'evaluasi_jumlah_topik.csv', 'text/csv')

with tab2:
    st.subheader(f'Kata kunci dan contoh unggahan — K={selected_k}')
    for i, words in enumerate(top_terms, start=1):
        topic_rows = pd.DataFrame({'Akun': df['akun'], 'Caption': df['caption_bersih'], 'Skor': W[:, i-1]})
        examples = topic_rows.sort_values('Skor', ascending=False).head(3)
        with st.expander(f'Topik {i}: ' + ', '.join(words[:5]), expanded=(i == 1)):
            st.write('**10 kata kunci teratas:** ' + ', '.join(words))
            for _, row in examples.iterrows():
                st.markdown(f"**{row['Akun']}** · skor {row['Skor']:.3f}")
                st.write(row['Caption'][:700] + ('…' if len(row['Caption']) > 700 else ''))
    counts = pd.Series(assigned + 1).value_counts().sort_index().rename_axis('Topik').reset_index(name='Jumlah unggahan')
    st.plotly_chart(px.bar(counts, x='Topik', y='Jumlah unggahan', title='Distribusi unggahan berdasarkan topik dominan'), use_container_width=True)

with tab3:
    st.subheader('Lembar validasi manual topik')
    st.write('Periksa kata kunci dan contoh caption. Beri skor kesesuaian label/topik berdasarkan keterwakilan contoh unggahan, bukan berdasarkan banyaknya likes.')
    validation_rows = []
    for i, words in enumerate(top_terms, start=1):
        subset = pd.DataFrame({'caption': df['caption_bersih'], 'akun': df['akun'], 'score': W[:, i-1]})
        sample = subset.sort_values('score', ascending=False).head(2)
        validation_rows.append({'Topik': i, 'Kata kunci': ', '.join(words[:8]), 'Contoh 1': sample.iloc[0]['caption'][:350], 'Contoh 2': sample.iloc[1]['caption'][:350]})
    review_df = pd.DataFrame(validation_rows)
    st.dataframe(review_df, use_container_width=True, hide_index=True)
    st.markdown('**Isi penilaian setelah membaca contoh caption:**')
    labels, scores, notes = [], [], []
    for i, words in enumerate(top_terms, start=1):
        a, b, c = st.columns([3,1,3])
        with a:
            labels.append(st.text_input(f'Label topik {i}', value='; '.join(words[:3]), key=f'label_{i}'))
        with b:
            scores.append(st.selectbox(f'Kesesuaian {i}', [1,2,3,4,5], index=2, key=f'score_{i}'))
        with c:
            notes.append(st.text_input(f'Catatan {i}', key=f'note_{i}', placeholder='Alasan label sesuai/tidak sesuai'))
    if st.button('Simpan dan unduh hasil validasi'):
        out = pd.DataFrame({'topik': range(1, selected_k+1), 'kata_kunci': [', '.join(x) for x in top_terms], 'label_manual': labels, 'skor_kesesuaian_1_5': scores, 'catatan': notes})
        st.download_button('Unduh validasi manual (CSV)', out.to_csv(index=False).encode('utf-8-sig'), 'validasi_manual_topik.csv', 'text/csv')

st.divider()
st.caption('Catatan metodologis: NPMI di aplikasi ini dihitung dari ko-kemunculan unigram pada caption yang telah dibersihkan. Nilai ini merupakan indikator internal sederhana, bukan evaluasi standar yang menggantikan penilaian substantif. Model dilatih ulang dari caption bersih; label topik awal pada workbook lama tidak dipaksakan ke model baru.')
