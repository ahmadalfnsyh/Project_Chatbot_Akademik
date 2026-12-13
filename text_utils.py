import re
from rapidfuzz import process, fuzz
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 1. KAMUS SLANG / SINGKATAN (Bahasa non-baku -> Baku)
SLANG_MAP = {
    "gak": "tidak",
    "ga": "tidak",
    "ngga": "tidak",
    "engga": "tidak",
    "enggak": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "gimana": "bagaimana",
    "kpn": "kapan",
    "brp": "berapa",
    "smt": "semester",
    "ijin": "izin",
}

# 2. KAMUS TYPO EKSPLISIT (Salah ketik -> Kata benar)
TYPO_MAP = {
    # Kata tanya & umum
    "gimna": "bagaimana",
    "bagaimna": "bagaimana",
    "dimna": "dimana",
    "dmana": "dimana",
    "apaka": "apakah",
    "apkh": "apakah",
    "mahasisa": "mahasiswa",
    "mahasisw": "mahasiswa",
    "mahaiswa": "mahasiswa",
    "adminitrasi": "administrasi",
    "administrsi": "administrasi",
    "dokumn": "dokumen",
    "onlien": "online",
    "onine": "online",

    # Jadwal kuliah
    "jadwla": "jadwal",
    "jadal": "jadwal",
    "tangal": "tanggal",
    "tnggal": "tanggal",
    "semseter": "semester",
    "semster": "semester",
    "perkuliahn": "perkuliahan",
    "perkuliahaan": "perkuliahan",
    "kuliha": "kuliah",
    "kuliahh": "kuliah",

    # UTS & UAS
    "tenggah": "tengah",
    "tngah": "tengah",
    "ujiaan": "ujian",
    "ujin": "ujian",
    "akhr": "akhir",
    "akir": "akhir",
    "akhri": "akhir",
    "uass": "uas",
    "uats": "uas",

    # Wisuda
    "wisdua": "wisuda",
    "wsiuda": "wisuda",
    "wisudaa": "wisuda",
    "wisud": "wisuda",
    "pendaftran": "pendaftaran",
    "pendaftarn": "pendaftaran",
    "pendafataran": "pendaftaran",
    "pendaptaran": "pendaftaran",
    "mendafatar": "mendaftar",
    "registarsi": "registrasi",
    "regitrasi": "registrasi",
    "regestrasi": "registrasi",
    "registras": "registrasi",
    "webiste": "website",
    "websit": "website",
    "weebsite": "website",
    "persayratan": "persyaratan",
    "persyaratn": "persyaratan",
    "persyratan": "persyaratan",
    "persaratan": "persyaratan",
    "syart": "syarat",
    "syrat": "syarat",
    "syaarat": "syarat",
    "skirpsi": "skripsi",
    "skrips": "skripsi",
    "skripsii": "skripsi",
    "revsisi": "revisi",
    "revis": "revisi",
    "tugass": "tugas",
    "akhirr": "akhir",

    # Cuti, Izin, Sispema
    "cutii": "cuti",
    "sementra": "sementara",
    "semntara": "sementara",
    "pengajuaan": "pengajuan",
    "prosedurr": "prosedur",
    "ijinn": "izin",
    "izinn": "izin",
    "perijinan": "perizinan",
    "berhalngan": "berhalangan",
    "hdir": "hadir",
    "sispemaa": "sispema",
    "sispeema": "sispema",
    "sispemma": "sispema",
    "sispemaah": "sispema",
    "point": "poin",
    "poiin": "poin",
}

CUSTOM_STOPWORDS = {
    "yang", "di", "ke", "dari", "pada", "untuk", "dengan", "dan", "atau",
    "ini", "itu", "ya", "dong", "sih", "nih", "deh", "saya", "aku", "mau", "ingin"
}


def build_vocabulary(intents_data, keyword_rules):
    """Membangun kamus kata valid dari dataset, rule, slang, dan typo."""
    vocab = set(SLANG_MAP.values()) | set(TYPO_MAP.values())

    for intent in intents_data["intents"]:
        for pattern in intent.get("patterns", []):
            vocab.update(re.findall(r"[a-zA-Z]+", pattern.lower()))

    for keywords in keyword_rules.values():
        for phrase in keywords:
            vocab.update(re.findall(r"[a-zA-Z]+", phrase.lower()))

    return vocab


def normalize_slang(words):
    """Tahap 1: Ubah kata slang/singkatan menjadi kata baku."""
    return [SLANG_MAP.get(w, w) for w in words]


def correct_typo(words, vocabulary=None):
    """Tahap 2: Perbaiki typo lewat kamus eksplisit lalu fuzzy matching."""
    corrected = []
    for w in words:
        # Cek kamus typo eksplisit dulu
        if w in TYPO_MAP:
            corrected.append(TYPO_MAP[w])
            continue

        # Jika vocabulary disediakan (saat runtime Flask), jalankan fuzzy matching
        if vocabulary and len(w) >= 4 and w not in vocabulary:
            match = process.extractOne(w, vocabulary, scorer=fuzz.ratio, score_cutoff=85)
            corrected.append(match[0] if match else w)
        else:
            corrected.append(w)

    return corrected


def clean_and_correct_text(text, vocabulary=None):
    """Pipeline lengkap: cleaning -> slang -> typo."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    words = text.split()

    words = normalize_slang(words)
    words = correct_typo(words, vocabulary=vocabulary)

    return " ".join(words)


def preprocess_text(text, vocabulary=None):
    """Pipeline lengkap untuk ML: cleaning -> slang -> typo -> stopword -> stemming."""
    cleaned = clean_and_correct_text(text, vocabulary=vocabulary)
    words = [w for w in cleaned.split() if w not in CUSTOM_STOPWORDS]
    return stemmer.stem(" ".join(words))