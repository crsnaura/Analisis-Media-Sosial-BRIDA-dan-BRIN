"""Konfigurasi terpusat: semua konstanta ada di sini agar mudah diaudit dan diubah."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

ACCOUNT_MAP = {
    "https://www.instagram.com/bridasurabaya/": "BRIDA Surabaya",
    "https://www.instagram.com/bridajatim/": "BRIDA Provinsi Jawa Timur",
    "https://www.instagram.com/brin_indonesia/": "BRIN",
}

REQUIRED_COLS = ["inputUrl", "caption", "timestamp", "type", "likesCount", "commentsCount", "url"]
OPTIONAL_COLS = ["id", "shortCode", "ownerUsername", "productType", "videoPlayCount",
                 "videoDuration", "isPinned", "locationName"]
KEEP_COLS = set(REQUIRED_COLS + OPTIONAL_COLS)

TIMEZONE = "Asia/Jakarta"
RANDOM_STATE = 42

DAY_ID = {"Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu", "Thursday": "Kamis",
          "Friday": "Jumat", "Saturday": "Sabtu", "Sunday": "Minggu"}
DAY_ORDER = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

CTA_WORDS = ("ikuti", "kunjungi", "daftar", "simak", "saksikan", "yuk", "klik", "link", "bergabung",
             "hadir", "jangan lewatkan", "tonton", "unduh", "kolaborasi")

STOP_ID = set("""yang dan di ke dari untuk dengan ini itu pada dalam sebagai akan telah sudah kami kita anda
mereka para oleh agar dapat lebih juga atau karena yaitu adalah hingga saat atas bagi melalui antara serta
menjadi tersebut setiap terus silakan yuk ayo bisa ada tidak masih hanya sangat banyak semua seperti sebuah
bahwa sehingga namun tetapi maka lalu kemudian sedang pun lah kah nya mari dll dsb yg dg utk dgn
sbg pd dr kpd tgl wib com www http https instagram link bio""".split())

# Ambang kualitas data (dipakai sebagai "quality gate")
GATES = {"min_posts_per_account": 30, "min_timestamp_parse_rate": 0.99, "min_likes_valid_rate": 0.80}
HIGH_ENGAGEMENT_QUANTILE = 0.5   # di atas median akun = engagement tinggi

# Token identitas akun/institusi: dibuang dari model topik agar topik mencerminkan TEMA, bukan nama akun.
BRAND_STOP = set("""brida bridajatim bridasurabaya brin risetinovasi brinindonesia kebunrayamangrove
inovboyo""".split())
