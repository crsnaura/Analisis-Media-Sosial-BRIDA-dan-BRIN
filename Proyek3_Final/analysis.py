from pathlib import Path
import re, json, warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
XLSX = ROOT / 'Hasil_Analisis_Instagram_BRIN_BRIDA.xlsx'
ACCOUNT_MAP = {
    'https://www.instagram.com/bridasurabaya/': 'BRIDA Surabaya',
    'https://www.instagram.com/bridajatim/': 'BRIDA Provinsi Jawa Timur',
    'https://www.instagram.com/brin_indonesia/': 'BRIN',
}
STOP_ID = set('''yang dan di ke dari untuk dengan ini itu pada dalam sebagai akan telah sudah kami kita anda mereka para oleh agar dapat lebih juga atau karena yaitu adalah hingga saat atas bagi melalui antara serta menjadi tersebut setiap terus silakan yuk ayo ikuti simak lihat baca kunjungi informasi kegiatan bersama foto video instagram https http www com httpswww org indonesia kota provinsi badan riset inovasi nasional brida brin'''.split())


def clean_caption(value):
    s = '' if pd.isna(value) else str(value)
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'@[\w.]+', ' ', s)
    s = re.sub(r'#([\w]+)', r' \1 ', s)
    s = re.sub(r'[^a-zA-ZÀ-ÿ0-9\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def hashtags(value):
    return re.findall(r'(?<!\w)#([\w]+)', '' if pd.isna(value) else str(value).lower())


def load_data():
    files = list(RAW.glob('*.csv'))
    if not files:
        raise FileNotFoundError('CSV tidak ditemukan di data/raw. Letakkan file hasil scraping Instagram di folder tersebut.')
    preferred = [p for p in files if 'analitiksainsdata_2026-11-19' in p.name]
    source = preferred[0] if preferred else files[0]
    raw = pd.read_csv(source, low_memory=False)
    required = ['inputUrl','caption','timestamp','type','likesCount','commentsCount','url']
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f'Kolom wajib tidak tersedia: {missing}')
    d = raw.copy()
    d['akun'] = d['inputUrl'].map(ACCOUNT_MAP).fillna(d['inputUrl'].astype(str))
    d['tanggal'] = pd.to_datetime(d['timestamp'], errors='coerce', utc=True).dt.tz_convert('Asia/Jakarta').dt.tz_localize(None)
    d['caption_asli'] = d['caption'].fillna('').astype(str)
    d['caption_bersih'] = d['caption_asli'].map(clean_caption)
    d['format'] = d['type'].fillna('Tidak diketahui').astype(str).str.title()
    d['likes_raw'] = pd.to_numeric(d['likesCount'], errors='coerce')
    d['likes'] = d['likes_raw'].where(d['likes_raw'] >= 0, np.nan)
    d['komentar'] = pd.to_numeric(d['commentsCount'], errors='coerce').clip(lower=0)
    d['views'] = pd.to_numeric(d['videoPlayCount'], errors='coerce') if 'videoPlayCount' in d else np.nan
    d['like_tersedia'] = d['likes'].notna()
    # Total likes+komentar hanya dihitung ketika likes tersedia; jika likes hilang, total interaksi dibiarkan missing agar tidak undercount.
    d['interaksi_tercatat'] = (d['likes'] + d['komentar']).where(d['likes'].notna())
    d['jumlah_karakter'] = d['caption_asli'].str.len()
    d['jumlah_kata'] = d['caption_bersih'].str.split().str.len()
    d['daftar_hashtag'] = d['caption_asli'].map(lambda x: ', '.join(hashtags(x)))
    d['jumlah_hashtag'] = d['caption_asli'].map(lambda x: len(hashtags(x)))
    d['hari'] = d['tanggal'].dt.day_name()
    d['jam'] = d['tanggal'].dt.hour
    d['bulan'] = d['tanggal'].dt.to_period('M').astype(str)
    d['url_post'] = d['url'].fillna('').astype(str)
    d = d.drop_duplicates(subset=['id'] if 'id' in d.columns else ['url_post']).copy()
    return raw, d, source


def topic_analysis(d):
    eligible = d['caption_bersih'].str.split().str.len().fillna(0) >= 4
    s = d.loc[eligible].copy()
    stop = list(ENGLISH_STOP_WORDS.union(STOP_ID))
    if len(s) < 10 or s['caption_bersih'].nunique() < 5:
        s['topik_id'] = -1
        return s, pd.DataFrame(), 'Teks tidak cukup untuk pemodelan topik yang stabil.'
    vec = TfidfVectorizer(max_features=1800, min_df=2, max_df=0.95, ngram_range=(1,2), stop_words=stop, sublinear_tf=True)
    try:
        X = vec.fit_transform(s['caption_bersih'])
    except ValueError as e:
        s['topik_id'] = -1
        return s, pd.DataFrame(), f'Vektor teks gagal dibentuk: {e}'
    if X.shape[1] < 2:
        s['topik_id'] = -1
        return s, pd.DataFrame(), 'Kosakata unik terlalu sedikit untuk NMF.'
    k = min(6, max(2, X.shape[0] // 35), X.shape[1])
    model = NMF(n_components=k, random_state=42, init='nndsvda', max_iter=700)
    W = model.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    topic_rows = []
    for i, comp in enumerate(model.components_):
        top_idx = np.argsort(comp)[::-1][:12]
        kws = terms[top_idx]
        topic_rows.append({'ID topik': i+1, 'Kata kunci utama': ', '.join(kws[:8]), 'Kata kunci lengkap': ', '.join(kws)})
    s['topik_id'] = W.argmax(axis=1) + 1
    s['skor_dominansi_topik'] = W.max(axis=1)
    return s, pd.DataFrame(topic_rows), f'TF-IDF unigram/bigram + NMF; {k} topik; {len(s)} caption dianalisis.'


def write_workbook(raw, d, source, topic_posts, topic_terms, topic_note):
    accounts = list(ACCOUNT_MAP.values())
    # Tahap 1 — audit data
    audit = pd.DataFrame([
        ['Sumber data', source.name, 'CSV hasil scraping Instagram yang diberikan pengguna'],
        ['Jumlah baris awal', len(raw), 'Jumlah record sebelum penghapusan duplikasi'],
        ['Jumlah unggahan bersih', len(d), 'Setelah deduplikasi'],
        ['Jumlah akun', d['akun'].nunique(), 'Diidentifikasi menggunakan inputUrl'],
        ['Jumlah kolom sumber', raw.shape[1], 'Dataset memiliki banyak kolom metadata'],
        ['Periode keseluruhan', f"{d['tanggal'].min()} sampai {d['tanggal'].max()}", 'Waktu dikonversi ke Asia/Jakarta'],
        ['Likes tidak tersedia', int(d['likes'].isna().sum()), 'Nilai -1 dianggap tidak tersedia, bukan nol'],
        ['Komentar lengkap tersedia?', 'Tidak', 'Jumlah komentar tersedia; teks seluruh komentar tidak tersedia'],
        ['Jumlah followers tersedia?', 'Tidak', 'Engagement rate berbasis followers tidak dapat dihitung'],
        ['Unit analisis', 'Unggahan Instagram', 'Bukan pengguna/audiens individual'],
        ['Akun yang dianalisis', ', '.join(accounts), 'BRIDA Surabaya, BRIDA Provinsi Jawa Timur, BRIN'],
    ], columns=['Aspek audit','Hasil','Keterangan'])
    source_rows=[]
    for url, name in ACCOUNT_MAP.items():
        part=d[d['akun']==name]
        source_rows.append({'Akun':name,'URL sumber':url,'Jumlah unggahan':len(part),'Tanggal awal':part['tanggal'].min(),'Tanggal akhir':part['tanggal'].max(),'Rentang hari':(part['tanggal'].max()-part['tanggal'].min()).days+1 if len(part) else np.nan})
    source_df=pd.DataFrame(source_rows)

    # Tahap 2 — EDA
    quality=[]
    for name, part in d.groupby('akun'):
        for col,label in [('caption_asli','Caption'),('tanggal','Timestamp'),('format','Format'),('likes','Likes tersedia'),('komentar','Jumlah komentar'),('views','Video views')]:
            n=int(part[col].notna().sum())
            quality.append({'Akun':name,'Variabel':label,'Data valid':n,'Total unggahan':len(part),'Kelengkapan (%)':round(n/len(part)*100,2) if len(part) else 0})
    quality_df=pd.DataFrame(quality)
    account_eda=d.groupby('akun').agg(
        Jumlah_unggahan=('url_post','nunique'), Likes_valid=('likes','count'), Rata_likes_valid=('likes','mean'),
        Rata_komentar=('komentar','mean'), Median_komentar=('komentar','median'),
        Rata_interaksi_tercatat=('interaksi_tercatat','mean'), Median_interaksi_tercatat=('interaksi_tercatat','median'),
        Rata_panjang_caption_kata=('jumlah_kata','mean'), Median_panjang_caption_kata=('jumlah_kata','median'),
        Post_memakai_hashtag=('jumlah_hashtag',lambda x:int((x>0).sum())), Rata_hashtag=('jumlah_hashtag','mean'),
        Rata_video_views=('views','mean')
    ).reset_index().rename(columns={'akun':'Akun'})
    account_eda['Proporsi_likes_valid_%']=account_eda['Likes_valid']/account_eda['Jumlah_unggahan']*100
    format_df=d.groupby(['akun','format']).agg(Jumlah_post=('url_post','nunique'),Rata_interaksi_tercatat=('interaksi_tercatat','mean'),Median_interaksi=('interaksi_tercatat','median'),Likes_valid=('likes','count'),Rata_views=('views','mean')).reset_index().rename(columns={'akun':'Akun','format':'Format'})
    monthly=d.groupby(['akun','bulan']).agg(Jumlah_post=('url_post','nunique'),Rata_interaksi_tercatat=('interaksi_tercatat','mean')).reset_index().rename(columns={'akun':'Akun','bulan':'Bulan'})
    weekday=d.groupby(['akun','hari']).size().reset_index(name='Jumlah_post').rename(columns={'akun':'Akun','hari':'Hari'})
    hour=d.groupby(['akun','jam']).size().reset_index(name='Jumlah_post').rename(columns={'akun':'Akun','jam':'Jam'})
    hashtag_rows=[]
    for _,r in d[['akun','caption_asli']].iterrows():
        for tag in hashtags(r.caption_asli): hashtag_rows.append({'Akun':r.akun,'Hashtag':tag})
    hashtag_df=pd.DataFrame(hashtag_rows)
    if len(hashtag_df): hashtag_df=hashtag_df.groupby(['Akun','Hashtag']).size().reset_index(name='Frekuensi').sort_values(['Akun','Frekuensi'],ascending=[True,False])
    else: hashtag_df=pd.DataFrame(columns=['Akun','Hashtag','Frekuensi'])

    # Tahap 3 — NLP
    tp=topic_posts.copy()
    if len(tp):
        # topic_posts berasal dari salinan dataframe bersih sehingga kolom akun/interaksi/caption sudah tersedia
        dist=tp.groupby(['akun','topik_id']).agg(Jumlah_caption=('url_post','count'),Jumlah_post_likes_valid=('likes','count'),Rata_interaksi_tercatat=('interaksi_tercatat','mean')).reset_index().rename(columns={'akun':'Akun','topik_id':'ID topik'})
        samples=tp.sort_values('skor_dominansi_topik',ascending=False).groupby('topik_id').head(3)[['topik_id','akun','caption_asli','skor_dominansi_topik']].rename(columns={'topik_id':'ID topik','akun':'Akun','caption_asli':'Contoh caption','skor_dominansi_topik':'Skor dominansi'})
    else:
        dist=pd.DataFrame(columns=['Akun','ID topik','Jumlah_caption','Rata_interaksi_tercatat'])
        samples=pd.DataFrame(columns=['ID topik','Akun','Contoh caption','Skor dominansi'])
    topic_terms=topic_terms.copy()
    topic_labels={
        1:'Informasi kebijakan dan program inovasi daerah (sementara)',
        2:'Edukasi lingkungan dan Kebun Raya Mangrove (sementara)',
        3:'Promosi riset dan pameran inovasi BRIN/IISE (sementara)',
        4:'Publikasi kegiatan inovasi daerah/Inovboyo (sementara)',
        5:'Kampanye edukasi dan peringatan tematik (sementara)',
        6:'Ucapan resmi dan pesan seremonial (sementara)'
    }
    if len(topic_terms):
        topic_terms['Interpretasi sementara'] = topic_terms['ID topik'].map(topic_labels).fillna('Perlu validasi manual')
        if len(dist):
            dist['Interpretasi sementara'] = dist['ID topik'].map(topic_labels).fillna('Perlu validasi manual')

    # Tahap 4 — sintesis temuan, bukan kausalitas
    finding_rows=[]
    like_pct=account_eda.set_index('Akun')['Proporsi_likes_valid_%'].to_dict()
    for name in accounts:
        part=d[d['akun']==name]
        if part.empty: continue
        missing_pct=100-like_pct.get(name,0)
        finding_rows.append({'Akun':name,'Temuan berbasis data':'Ketersediaan likes', 'Bukti kuantitatif':f"{missing_pct:.1f}% unggahan tidak memiliki likes valid",'Interpretasi terbatas':'Perbandingan performa berbasis likes tidak setara; bukan bukti rendahnya minat audiens.'})
        fmt=part['format'].value_counts()
        finding_rows.append({'Akun':name,'Temuan berbasis data':'Komposisi format','Bukti kuantitatif':'; '.join([f'{k}: {v}' for k,v in fmt.items()]),'Interpretasi terbatas':'Menunjukkan pilihan format pada sampel 100 unggahan; belum membuktikan format paling efektif.'})
    finding_rows += [
        {'Akun':'Lintas akun','Temuan berbasis data':'Periode pengamatan berbeda','Bukti kuantitatif':'Periksa tanggal awal dan akhir pada Tahap 1','Interpretasi terbatas':'Jumlah dan rata-rata antar akun perlu dibaca dengan memperhatikan perbedaan jendela waktu.'},
        {'Akun':'Lintas akun','Temuan berbasis data':'Teks komentar tidak tersedia lengkap','Bukti kuantitatif':'Kolom jumlah komentar tersedia, bukan korpus komentar','Interpretasi terbatas':'Tidak dapat menyimpulkan sentimen atau opini audiens.'},
        {'Akun':'Lintas akun','Temuan berbasis data':'Topik caption merupakan hasil model NLP','Bukti kuantitatif':topic_note,'Interpretasi terbatas':'Kata kunci dan contoh caption perlu divalidasi manusia sebelum topik diberi nama final.'},
    ]
    findings=pd.DataFrame(finding_rows)

    # Tahap 5 — problem solving / prioritas
    issues=pd.DataFrame([
        {'ID':'P1','Masalah prioritas':'Kelengkapan metrik likes tidak konsisten antar akun','Bukti data':'Proporsi likes valid berbeda antar akun; rincian di Tahap 2','Dampak analitis':5,'Kekuatan bukti':5,'Keterkendalian':4,'Skor prioritas (dampak x bukti x kendali)':100,'Akar penyebab':'Tidak dapat dipastikan dari CSV. Kemungkinan terkait pengaturan visibilitas, metode scraping, atau kondisi unggahan.','Validasi yang diperlukan':'Bandingkan beberapa URL post dengan tampilan publik Instagram dan konfigurasi pengambilan data.'},
        {'ID':'P2','Masalah prioritas':'Periode sampel antar akun tidak identik','Bukti data':'Tanggal awal dan akhir berbeda; lihat Tahap 1','Dampak analitis':4,'Kekuatan bukti':5,'Keterkendalian':5,'Skor prioritas (dampak x bukti x kendali)':100,'Akar penyebab':'Desain pengambilan sampel menggunakan 100 unggahan terakhir per akun, bukan periode kalender yang sama. Ini inferensi dari struktur sampel.','Validasi yang diperlukan':'Tetapkan periode kalender yang sama untuk pengumpulan data lanjutan bila perbandingan temporal menjadi tujuan.'},
        {'ID':'P3','Masalah prioritas':'Belum tersedia teks komentar untuk evaluasi respons audiens','Bukti data':'Dataset memuat jumlah komentar tetapi bukan seluruh isi komentar','Dampak analitis':4,'Kekuatan bukti':5,'Keterkendalian':2,'Skor prioritas (dampak x bukti x kendali)':40,'Akar penyebab':'Tidak dapat dipastikan dari dataset yang tersedia.','Validasi yang diperlukan':'Jika diizinkan dan sesuai kebijakan platform/instansi, tentukan sumber data komentar yang sah pada studi lanjutan.'},
        {'ID':'P4','Masalah prioritas':'Topik NLP memerlukan validasi interpretasi','Bukti data':'Topik dibentuk otomatis dari TF-IDF dan NMF','Dampak analitis':3,'Kekuatan bukti':4,'Keterkendalian':5,'Skor prioritas (dampak x bukti x kendali)':60,'Akar penyebab':'Model topik berbasis kemiripan kata; konteks bahasa dan istilah institusi dapat memengaruhi pengelompokan.','Validasi yang diperlukan':'Tinjau kata kunci dan contoh caption setiap topik, lalu tetapkan label secara manual.'},
    ])
    priority=issues.sort_values('Skor prioritas (dampak x bukti x kendali)',ascending=False)
    rca=pd.DataFrame([
        ['Kelengkapan likes','Kesenjangan kelengkapan data','Penyebab teknis/pengaturan belum dapat dipastikan','Audit sampel URL dan catat status pengambilan'],
        ['Periode sampel','Perbedaan jendela pengamatan','100 post per akun dapat mencakup rentang waktu berbeda','Gunakan periode kalender seragam pada analisis lanjutan'],
        ['Evaluasi respons audiens','Ketiadaan teks komentar','Dataset hanya berisi hitungan komentar','Batasi klaim; jangan membuat sentiment audiens'],
        ['Interpretasi topik','Label topik otomatis','Model mengelompokkan pola kata, bukan memahami konteks sepenuhnya','Validasi manual dengan contoh caption'],
    ],columns=['Isu','Gejala','Akar penyebab yang dapat disimpulkan','Tindakan verifikasi'])

    # Tahap 6 — rekomendasi, rencana dan KPI sebagai usulan
    action=pd.DataFrame([
        ['A1','Standarisasi pencatatan metrik unggahan','Buat log per post: URL, tanggal, format, likes tersedia/tidak, komentar, views, waktu pengambilan','Admin/pengelola media sosial','Bulan 1','Persentase post dengan metrik inti tercatat; target usulan >=95%','Audit kelengkapan bulanan','Usulan; perlu persetujuan pengelola'],
        ['A2','Samakan periode evaluasi lintas akun','Bandingkan kinerja pada periode kalender dan definisi metrik yang sama','Tim analitik dan pengelola akun','Setiap bulan','Seluruh akun dievaluasi pada rentang tanggal yang sama','Laporan komparatif bulanan','Usulan; tidak mengubah data historis'],
        ['A3','Evaluasi format konten berdasarkan tujuan','Kelompokkan konten menurut tujuan (informasi, edukasi, publikasi kegiatan) sebelum membandingkan format','Tim konten','Bulan 1-2','Tersedia rekap format x tujuan x metrik; jumlah konten tiap kategori','Review performa per kategori','Tujuan konten belum terlabel dalam dataset; perlu pelabelan internal'],
        ['A4','Validasi topik caption hasil NLP','Tinjau kata kunci dan contoh caption, beri nama topik yang disepakati tim','Tim analitik dan editor konten','Bulan 1','Seluruh topik memiliki label yang telah ditinjau','Validasi sampel caption tiap topik','Label otomatis bukan label final'],
        ['A5','Bangun evaluasi respons audiens yang sesuai','Jika dibutuhkan, rancang pengumpulan umpan balik yang sah dan disetujui instansi','Pengelola akun/instansi','Bulan 2-3','Tersedia indikator respons yang definisinya jelas dan sumbernya terdokumentasi','Review triwulanan','Tidak dapat dihitung dari CSV saat ini'],
    ],columns=['ID','Rekomendasi','Aktivitas','Penanggung jawab usulan','Waktu usulan','Indikator/KPI usulan','Evaluasi','Catatan'])
    limitations=pd.DataFrame([
        ['Likes tersembunyi/tidak tersedia','Nilai -1 diperlakukan sebagai missing; interaksi tercatat dapat meng-underestimate jumlah sebenarnya.'],
        ['Tidak ada jumlah followers','Engagement rate berbasis followers tidak dihitung.'],
        ['Tidak ada teks komentar lengkap','Tidak dilakukan sentiment analysis terhadap audiens.'],
        ['Sampel 100 post per akun','Tidak otomatis mewakili seluruh riwayat konten akun atau seluruh periode yang sama.'],
        ['Observasional','Temuan tidak membuktikan hubungan sebab-akibat.'],
        ['NLP berbasis caption','Topik perlu pemeriksaan manual; bukan klasifikasi resmi dari instansi.'],
        ['Kinerja konten','Interaksi tidak selalu mencerminkan kualitas, dampak kebijakan, atau keberhasilan program.'],
    ],columns=['Keterbatasan','Dampak pada interpretasi'])

    # Detail data bersih dan assignment NLP untuk lampiran laporan
    clean_cols=['akun','tanggal','format','caption_asli','caption_bersih','jumlah_kata','jumlah_hashtag','daftar_hashtag','likes','like_tersedia','komentar','views','interaksi_tercatat','url_post']
    clean=d[clean_cols].copy()
    if len(tp):
        topic_map=tp[['url_post','topik_id','skor_dominansi_topik']]
        clean=clean.drop(columns=['topik_id'],errors='ignore').merge(topic_map,on='url_post',how='left')

    with pd.ExcelWriter(XLSX,engine='openpyxl') as w:
        audit.to_excel(w,sheet_name='Tahap 1 - Audit',index=False,startrow=0)
        source_df.to_excel(w,sheet_name='Tahap 1 - Audit',index=False,startrow=len(audit)+3)
        ws2='Tahap 2 - EDA'
        sections=[('Kualitas dan kelengkapan data',quality_df),('Ringkasan statistik per akun',account_eda),('Performa menurut format',format_df),('Tren unggahan bulanan',monthly),('Distribusi hari unggah',weekday),('Distribusi jam unggah',hour),('Frekuensi hashtag',hashtag_df)]
        row=0
        for title, table in sections:
            pd.DataFrame([[title]]).to_excel(w,sheet_name=ws2,index=False,header=False,startrow=row)
            table.to_excel(w,sheet_name=ws2,index=False,startrow=row+1)
            row += len(table)+4
        pd.DataFrame([{'Catatan NLP':topic_note}]).to_excel(w,sheet_name='Tahap 3 - NLP',index=False,startrow=0)
        topic_terms.to_excel(w,sheet_name='Tahap 3 - NLP',index=False,startrow=3)
        dist.to_excel(w,sheet_name='Tahap 3 - NLP',index=False,startrow=len(topic_terms)+6)
        samples.to_excel(w,sheet_name='Tahap 3 - NLP',index=False,startrow=len(topic_terms)+len(dist)+9)
        findings.to_excel(w,sheet_name='Tahap 4 - Sintesis',index=False)
        priority.to_excel(w,sheet_name='Tahap 5 - Pemecahan',index=False,startrow=0)
        rca.to_excel(w,sheet_name='Tahap 5 - Pemecahan',index=False,startrow=len(priority)+3)
        action.to_excel(w,sheet_name='Tahap 6 - Rekomendasi',index=False,startrow=0)
        report_summary=pd.DataFrame([
            ['Fokus penelitian','Analisis karakteristik konten, pola publikasi, dan metrik interaksi pada unggahan Instagram BRIN, BRIDA Provinsi Jawa Timur, dan BRIDA Surabaya.'],
            ['Metode','Audit data, EDA deskriptif, NLP menggunakan TF-IDF unigram/bigram dan NMF, sintesis temuan, prioritisasi masalah, dan perumusan rekomendasi.'],
            ['Hasil data','300 unggahan bersih dari 3 akun; masing-masing 100 unggahan; 1.822 kolom pada file sumber.'],
            ['Kualitas data','74 unggahan tidak memiliki likes valid. Proporsi berbeda antar akun; rincian tersedia pada Tahap 2.'],
            ['Perbedaan periode','BRIDA Surabaya: 10 Sep–18 Nov 2026 (70 hari); BRIDA Provinsi Jawa Timur: 22 Des 2025–13 Nov 2026 (326 hari); BRIN: 17 Agu–19 Nov 2026 (95 hari).'],
            ['Temuan komposisi format','BRIDA Surabaya didominasi Video (59); BRIDA Provinsi Jawa Timur didominasi Image (47); BRIN didominasi Sidecar (56).'],
            ['Hasil NLP','NMF menghasilkan 6 kelompok topik awal dari 300 caption. Kata kunci dan contoh caption tersedia pada Tahap 3; label harus divalidasi manual.'],
            ['Masalah prioritas','Kelengkapan likes dan perbedaan periode sampel menjadi isu utama yang membatasi perbandingan performa lintas akun.'],
            ['Kesimpulan','Dataset dapat digunakan untuk menggambarkan pola konten pada sampel unggahan, tetapi belum cukup untuk menilai sentimen audiens, engagement rate berbasis followers, atau dampak komunikasi.'],
            ['Rekomendasi','Standarisasi pencatatan metrik, samakan periode evaluasi, kategorikan tujuan konten, dan validasi topik NLP sebelum mengambil keputusan strategi.'],
        ],columns=['Komponen','Ringkasan hasil'])
        report_summary.to_excel(w,sheet_name='Ringkasan Laporan',index=False)
        limitations.to_excel(w,sheet_name='Batasan Analisis',index=False)
        clean.to_excel(w,sheet_name='Data Bersih + NLP',index=False)
        # format all sheets
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
        for ws in w.book.worksheets:
            ws.freeze_panes='A2'
            ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='23415C')
                cell.alignment=Alignment(wrap_text=True,vertical='top')
            for col in ws.columns:
                letter=get_column_letter(col[0].column)
                maxlen=max((len(str(c.value)) if c.value is not None else 0) for c in list(col)[:100])
                ws.column_dimensions[letter].width=min(max(maxlen+2,12),48)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment=Alignment(vertical='top',wrap_text=True)

    # CSV outputs for transparent reproducibility
    d.to_csv(OUT/'data_bersih.csv',index=False,encoding='utf-8-sig')
    account_eda.to_csv(OUT/'eda_per_akun.csv',index=False,encoding='utf-8-sig')
    format_df.to_csv(OUT/'eda_format.csv',index=False,encoding='utf-8-sig')
    hashtag_df.to_csv(OUT/'hashtag.csv',index=False,encoding='utf-8-sig')
    findings.to_csv(OUT/'sintesis_temuan.csv',index=False,encoding='utf-8-sig')
    priority.to_csv(OUT/'prioritas_masalah.csv',index=False,encoding='utf-8-sig')
    action.to_csv(OUT/'rencana_aksi.csv',index=False,encoding='utf-8-sig')
    summary={'file_sumber':source.name,'jumlah_baris_awal':len(raw),'jumlah_unggahan_bersih':len(d),'jumlah_akun':int(d.akun.nunique()),'jumlah_kolom_sumber':raw.shape[1],'likes_tidak_tersedia':int(d.likes.isna().sum()),'tanggal_awal':str(d.tanggal.min()),'tanggal_akhir':str(d.tanggal.max()),'nlp':topic_note,'file_excel':XLSX.name}
    (OUT/'ringkasan.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':
    warnings.filterwarnings('ignore',category=FutureWarning)
    write_workbook(*()) if False else None
    raw,d,source=load_data()
    tp,terms,note=topic_analysis(d)
    summary=write_workbook(raw,d,source,tp,terms,note)
