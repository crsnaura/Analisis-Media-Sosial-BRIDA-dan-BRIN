from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
XLSX=ROOT/'Hasil_Analisis_Instagram_BRIN_BRIDA.xlsx'
st.set_page_config(page_title='Analisis Instagram BRIN & BRIDA',page_icon='📊',layout='wide')
st.title('Analisis Media Sosial Instagram BRIN dan BRIDA')
st.caption('Analisis 300 unggahan dari tiga akun berdasarkan dataset scraping yang diberikan.')
if not (OUT/'data_bersih.csv').exists() or not XLSX.exists():
    st.warning('Output analisis belum tersedia. Jalankan analysis.py terlebih dahulu.')
    st.stop()
df=pd.read_csv(OUT/'data_bersih.csv',low_memory=False)
for c in ['tanggal']:
    df[c]=pd.to_datetime(df[c],errors='coerce')
accounts=sorted(df['akun'].dropna().unique())
selected=st.multiselect('Pilih akun untuk ditampilkan',accounts,default=accounts)
d=df[df['akun'].isin(selected)].copy()
summary=json.loads((OUT/'ringkasan.json').read_text(encoding='utf-8'))
st.info(f"Sumber: {summary['file_sumber']} | {summary['jumlah_unggahan_bersih']} unggahan | {summary['jumlah_akun']} akun | {summary['likes_tidak_tersedia']} unggahan tanpa likes valid")

m1,m2,m3,m4=st.columns(4)
m1.metric('Jumlah unggahan',f'{len(d):,}')
m2.metric('Likes tersedia',f'{int(d.likes.notna().sum()):,}')
m3.metric('Komentar tercatat',f'{int(d.komentar.fillna(0).sum()):,}')
m4.metric('Rata-rata likes valid',f'{d.likes.mean():,.1f}' if d.likes.notna().any() else '-')
st.warning('Likes yang tidak tersedia tidak dianggap nol. Total interaksi likes+komentar hanya dihitung ketika likes tersedia. Tidak tersedia teks komentar lengkap maupun jumlah followers, sehingga dashboard tidak menyajikan sentiment audiens atau engagement rate berbasis followers.')

tabs=st.tabs(['Ringkasan','Tahap 1 · Audit','Tahap 2 · EDA','Tahap 3 · NLP','Tahap 4 · Sintesis','Tahap 5 · Pemecahan','Tahap 6 · Rekomendasi','Data unggahan'])
with tabs[0]:
    st.subheader('Ringkasan per akun')
    acc=pd.read_excel(XLSX,sheet_name='Tahap 2 - EDA',header=None)
    # Read the exported aggregate directly from the pipeline CSV for reliable dashboard rendering.
    a=pd.read_csv(OUT/'eda_per_akun.csv')
    a=a[a.Akun.isin(selected)]
    st.dataframe(a,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1:
        st.plotly_chart(px.bar(a,x='Akun',y='Jumlah_unggahan',color='Akun',title='Jumlah unggahan dalam sampel'),use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(a,x='Akun',y='Proporsi_likes_valid_%',color='Akun',title='Ketersediaan likes valid (%)'),use_container_width=True)
    st.subheader('Komposisi format')
    f=pd.read_csv(OUT/'eda_format.csv'); f=f[f.Akun.isin(selected)]
    st.plotly_chart(px.bar(f,x='Akun',y='Jumlah_post',color='Format',barmode='stack',title='Distribusi format unggahan per akun'),use_container_width=True)
with tabs[1]:
    st.subheader('Audit sumber dan cakupan')
    audit=pd.read_excel(XLSX,sheet_name='Tahap 1 - Audit',header=None)
    st.dataframe(audit.dropna(how='all'),use_container_width=True,hide_index=True)
with tabs[2]:
    st.subheader('Kualitas data dan statistik deskriptif')
    q=pd.read_excel(XLSX,sheet_name='Tahap 2 - EDA',header=None)
    st.dataframe(q.dropna(how='all'),use_container_width=True,hide_index=True)
    month=df[df.akun.isin(selected)].groupby(['bulan','akun']).size().reset_index(name='jumlah_post')
    st.plotly_chart(px.line(month,x='bulan',y='jumlah_post',color='akun',markers=True,title='Tren jumlah unggahan per bulan'),use_container_width=True)
    h=pd.read_csv(OUT/'hashtag.csv')
    h=h[h.Akun.isin(selected)]
    if len(h):
        top=h.sort_values('Frekuensi',ascending=False).groupby('Akun').head(10)
        st.plotly_chart(px.bar(top,x='Frekuensi',y='Hashtag',color='Akun',orientation='h',title='10 hashtag teratas per akun'),use_container_width=True)
with tabs[3]:
    st.subheader('Pemodelan topik caption: TF-IDF + NMF')
    nlp=pd.read_excel(XLSX,sheet_name='Tahap 3 - NLP',header=None)
    st.dataframe(nlp.dropna(how='all'),use_container_width=True,hide_index=True)
    st.caption('Topik merupakan pengelompokan otomatis. Nama/interpretasi topik harus ditinjau dengan membaca contoh caption; bukan label resmi dari organisasi.')
with tabs[4]:
    st.subheader('Sintesis temuan')
    x=pd.read_excel(XLSX,sheet_name='Tahap 4 - Sintesis')
    st.dataframe(x[x.Akun.isin(selected+['Lintas akun'])],use_container_width=True,hide_index=True)
with tabs[5]:
    st.subheader('Prioritas masalah dan analisis akar masalah')
    x=pd.read_excel(XLSX,sheet_name='Tahap 5 - Pemecahan',header=None)
    st.dataframe(x.dropna(how='all'),use_container_width=True,hide_index=True)
    st.caption('Skor prioritas merupakan alat bantu penilaian awal berbasis dampak, kekuatan bukti, dan keterkendalian; bukan hasil pengukuran eksternal.')
with tabs[6]:
    st.subheader('Rekomendasi dan rencana aksi')
    x=pd.read_excel(XLSX,sheet_name='Tahap 6 - Rekomendasi')
    st.dataframe(x,use_container_width=True,hide_index=True)
    st.caption('Rekomendasi merupakan usulan berbasis temuan dataset dan perlu dikonfirmasi oleh pengelola akun/instansi.')
with tabs[7]:
    st.subheader('Data unggahan yang telah dibersihkan')
    cols=['akun','tanggal','format','caption_asli','jumlah_kata','jumlah_hashtag','likes','like_tersedia','komentar','views','interaksi_tercatat','url_post']
    st.dataframe(d[cols],use_container_width=True,height=460,hide_index=True)
    st.download_button('Unduh data sesuai filter (CSV)',d[cols].to_csv(index=False).encode('utf-8-sig'),'data_filter_instagram.csv','text/csv')
st.divider()
st.download_button('Unduh workbook hasil seluruh tahap (Excel)',XLSX.read_bytes(),XLSX.name,'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
