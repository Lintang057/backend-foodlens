"""
Dataset bahan makanan Indonesia untuk Supervised Learning.
Setiap label bahan makanan dipetakan ke fitur warna dominan (R, G, B)
yang diambil dari gambar sample, disertai rekomendasi resep.
"""

import numpy as np

# ─────────────────────────────────────────────
# DATA TRAINING
# Format: (nama_bahan, mean_R, mean_G, mean_B)
# Nilai RGB diambil dari representasi warna rata-rata bahan
# ─────────────────────────────────────────────
TRAINING_DATA = [
    # === Sayuran ===
    ("bayam",        60,  130,  60),
    ("bayam",        55,  125,  55),
    ("bayam",        65,  140,  65),
    ("kangkung",     50,  120,  50),
    ("kangkung",     45,  115,  52),
    ("kangkung",     55,  125,  48),
    ("wortel",      230,  120,  30),
    ("wortel",      225,  115,  25),
    ("wortel",      235,  125,  35),
    ("tomat",       220,   50,  40),
    ("tomat",       215,   45,  35),
    ("tomat",       225,   55,  45),
    ("bawang_merah",200,   80,  80),
    ("bawang_merah",195,   75,  75),
    ("bawang_merah",205,   85,  82),
    ("bawang_putih",230,  220, 200),
    ("bawang_putih",235,  225, 205),
    ("bawang_putih",228,  218, 198),
    ("cabai_merah",  240,  30,  30),
    ("cabai_merah",  235,  25,  25),
    ("cabai_merah",  245,  35,  35),
    ("cabai_hijau",  60,  160,  40),
    ("cabai_hijau",  55,  155,  38),
    ("cabai_hijau",  65,  165,  42),
    ("kentang",     210,  185, 100),
    ("kentang",     205,  180,  95),
    ("kentang",     215,  190, 105),
    ("terong",       80,   40, 120),
    ("terong",       75,   38, 118),
    ("terong",       85,   42, 122),
    ("jagung",      240,  210,  60),
    ("jagung",      235,  205,  58),
    ("jagung",      245,  215,  62),
    ("timun",       140,  190, 100),
    ("timun",       138,  188,  98),
    ("timun",       142,  192, 102),

    # === Protein Hewani ===
    ("ayam",        230,  200, 150),
    ("ayam",        225,  195, 145),
    ("ayam",        235,  205, 155),
    ("daging_sapi", 160,   60,  60),
    ("daging_sapi", 155,   55,  55),
    ("daging_sapi", 165,   65,  65),
    ("ikan",        200,  210, 220),
    ("ikan",        195,  205, 215),
    ("ikan",        205,  215, 225),
    ("udang",       220,  130,  90),
    ("udang",       215,  125,  85),
    ("udang",       225,  135,  95),
    ("telur",       240,  225, 180),
    ("telur",       238,  222, 178),
    ("telur",       242,  228, 182),
    ("tahu",        240,  235, 210),
    ("tahu",        238,  232, 208),
    ("tahu",        242,  238, 212),
    ("tempe",       190,  165, 120),
    ("tempe",       185,  160, 115),
    ("tempe",       195,  170, 125),

    # === Bumbu & Rempah ===
    ("jahe",        200,  160,  80),
    ("jahe",        195,  155,  75),
    ("jahe",        205,  165,  85),
    ("kunyit",      240,  190,  30),
    ("kunyit",      238,  188,  28),
    ("kunyit",      242,  192,  32),
    ("kemiri",      210,  195, 150),
    ("kemiri",      205,  190, 145),
    ("kemiri",      215,  200, 155),
    ("serai",       160,  185,  90),
    ("serai",       158,  183,  88),
    ("serai",       162,  187,  92),
    ("daun_jeruk",   50,  140,  50),
    ("daun_jeruk",   48,  138,  48),
    ("daun_jeruk",   52,  142,  52),

    # === Karbohidrat ===
    ("nasi",        245,  242, 235),
    ("nasi",        243,  240, 233),
    ("nasi",        247,  244, 237),
    ("mie",         235,  215, 130),
    ("mie",         233,  213, 128),
    ("mie",         237,  217, 132),
    ("roti",        220,  195, 140),
    ("roti",        218,  193, 138),
    ("roti",        222,  197, 142),
    ("singkong",    235,  225, 190),
    ("singkong",    233,  223, 188),
    ("singkong",    237,  227, 192),
    ("ubi_jalar",   210,  120,  60),
    ("ubi_jalar",   208,  118,  58),
    ("ubi_jalar",   212,  122,  62),

    # === Buah ===
    ("pisang",      240,  220,  80),
    ("pisang",      238,  218,  78),
    ("pisang",      242,  222,  82),
    ("mangga",      255,  190,  30),
    ("mangga",      253,  188,  28),
    ("pepaya",      240,  150,  60),
    ("pepaya",      238,  148,  58),
    ("pepaya",      242,  152,  62),
    ("jeruk",       240,  160,  40),
    ("jeruk",       238,  158,  38),
    ("jeruk",       242,  162,  42),
    ("semangka",    210,   50,  70),
    ("semangka",    208,   48,  68),
    ("semangka",    212,   52,  72),
]

# ─────────────────────────────────────────────
# RESEP REKOMENDASI PER BAHAN
# ─────────────────────────────────────────────
RECIPE_RECOMMENDATIONS = {
    "bayam": {
        "resep": "Tumis Bayam Bawang Putih",
        "bahan": ["bayam segar 200g", "bawang putih 3 siung", "garam", "minyak goreng"],
        "langkah": [
            "Cuci bayam hingga bersih",
            "Tumis bawang putih hingga harum",
            "Masukkan bayam, aduk rata",
            "Tambah garam, masak 3 menit",
            "Sajikan panas"
        ],
        "waktu": "10 menit",
        "porsi": "2 orang"
    },
    "kangkung": {
        "resep": "Cah Kangkung Terasi",
        "bahan": ["kangkung 300g", "terasi 1 sdt", "bawang merah 3 butir", "cabai merah 2 buah"],
        "langkah": [
            "Bersihkan kangkung",
            "Tumis bumbu hingga harum",
            "Masukkan kangkung, masak sebentar",
            "Sajikan"
        ],
        "waktu": "10 menit",
        "porsi": "2 orang"
    },
    "wortel": {
        "resep": "Sup Wortel Kentang",
        "bahan": ["wortel 2 buah", "kentang 2 buah", "bawang putih", "kaldu ayam"],
        "langkah": [
            "Potong wortel dan kentang",
            "Tumis bawang putih",
            "Tambahkan air dan kaldu",
            "Masak hingga empuk",
            "Beri garam dan merica"
        ],
        "waktu": "25 menit",
        "porsi": "3 orang"
    },
    "tomat": {
        "resep": "Sambal Tomat Segar",
        "bahan": ["tomat 3 buah", "cabai merah 5 buah", "bawang merah 3 butir", "garam"],
        "langkah": [
            "Goreng sebentar semua bahan",
            "Ulek kasar",
            "Tambah garam dan gula",
            "Sajikan"
        ],
        "waktu": "15 menit",
        "porsi": "4 orang"
    },
    "bawang_merah": {
        "resep": "Bawang Goreng Renyah",
        "bahan": ["bawang merah 200g", "minyak goreng 200ml", "garam secukupnya"],
        "langkah": [
            "Iris tipis bawang merah",
            "Taburi garam, diamkan 10 menit",
            "Goreng dalam minyak panas hingga keemasan",
            "Tiriskan dan simpan"
        ],
        "waktu": "20 menit",
        "porsi": "banyak"
    },
    "bawang_putih": {
        "resep": "Nasi Goreng Bawang Putih",
        "bahan": ["nasi putih 2 piring", "bawang putih 5 siung", "kecap manis", "telur 2 butir"],
        "langkah": [
            "Tumis bawang putih cincang hingga keemasan",
            "Masukkan telur, orak-arik",
            "Tambahkan nasi, aduk rata",
            "Beri kecap, garam, merica",
            "Sajikan dengan pelengkap"
        ],
        "waktu": "15 menit",
        "porsi": "2 orang"
    },
    "cabai_merah": {
        "resep": "Sambal Merah Pedas",
        "bahan": ["cabai merah 10 buah", "bawang merah 5 butir", "tomat 1 buah", "garam"],
        "langkah": [
            "Goreng cabai, bawang, tomat",
            "Ulek hingga halus",
            "Tambah garam dan gula",
            "Tumis sebentar"
        ],
        "waktu": "20 menit",
        "porsi": "6 orang"
    },
    "cabai_hijau": {
        "resep": "Oseng Cabai Hijau",
        "bahan": ["cabai hijau 15 buah", "petai 1 papan", "udang 200g", "bawang merah"],
        "langkah": [
            "Iris cabai hijau",
            "Tumis bawang dan udang",
            "Masukkan cabai dan petai",
            "Bumbui dengan garam dan kecap"
        ],
        "waktu": "20 menit",
        "porsi": "3 orang"
    },
    "kentang": {
        "resep": "Perkedel Kentang",
        "bahan": ["kentang 500g", "telur 2 butir", "daun bawang", "merica", "garam"],
        "langkah": [
            "Rebus dan haluskan kentang",
            "Campur dengan telur dan bumbu",
            "Bentuk bulat pipih",
            "Goreng hingga keemasan"
        ],
        "waktu": "30 menit",
        "porsi": "4 orang"
    },
    "terong": {
        "resep": "Terong Balado",
        "bahan": ["terong ungu 2 buah", "cabai merah 5 buah", "bawang merah 4 butir", "tomat"],
        "langkah": [
            "Goreng terong hingga layu",
            "Buat sambal balado",
            "Masak terong dengan sambal",
            "Sajikan"
        ],
        "waktu": "25 menit",
        "porsi": "3 orang"
    },
    "jagung": {
        "resep": "Jagung Bakar Manis",
        "bahan": ["jagung manis 3 buah", "mentega", "garam", "kecap manis"],
        "langkah": [
            "Rebus jagung 10 menit",
            "Oles mentega dan kecap",
            "Bakar di atas bara",
            "Sajikan panas"
        ],
        "waktu": "25 menit",
        "porsi": "3 orang"
    },
    "timun": {
        "resep": "Acar Timun Wortel",
        "bahan": ["timun 2 buah", "wortel 1 buah", "cuka 2 sdm", "gula 1 sdm", "garam"],
        "langkah": [
            "Potong timun dan wortel",
            "Campurkan cuka, gula, garam",
            "Rendam sayuran dalam larutan",
            "Diamkan 30 menit sebelum disajikan"
        ],
        "waktu": "35 menit",
        "porsi": "4 orang"
    },
    "ayam": {
        "resep": "Ayam Goreng Kremes",
        "bahan": ["ayam 1 ekor", "kunyit 1 ruas", "jahe 1 ruas", "bawang putih 5 siung", "garam"],
        "langkah": [
            "Lumuri ayam dengan bumbu halus",
            "Marinasi 30 menit",
            "Rebus hingga matang",
            "Goreng hingga kecokelatan",
            "Sajikan dengan sambal"
        ],
        "waktu": "60 menit",
        "porsi": "4 orang"
    },
    "daging_sapi": {
        "resep": "Rendang Daging Sapi",
        "bahan": ["daging sapi 500g", "santan 400ml", "cabai merah 10 buah", "serai", "lengkuas"],
        "langkah": [
            "Haluskan bumbu rendang",
            "Tumis bumbu hingga harum",
            "Masukkan daging, aduk",
            "Tuang santan, masak api kecil",
            "Masak 2-3 jam hingga kering"
        ],
        "waktu": "180 menit",
        "porsi": "6 orang"
    },
    "ikan": {
        "resep": "Ikan Bakar Kecap",
        "bahan": ["ikan 1 ekor (500g)", "kecap manis 3 sdm", "bawang putih 3 siung", "jahe"],
        "langkah": [
            "Bersihkan ikan, beri irisan",
            "Marinasi dengan bumbu",
            "Bakar sambil diolesi kecap",
            "Balik, ulangi hingga matang"
        ],
        "waktu": "30 menit",
        "porsi": "2 orang"
    },
    "udang": {
        "resep": "Udang Saus Padang",
        "bahan": ["udang 300g", "saus padang 3 sdm", "bawang bombay", "tomat", "cabai"],
        "langkah": [
            "Bersihkan udang",
            "Tumis bawang dan cabai",
            "Masukkan udang, masak hingga merah",
            "Tambahkan saus padang",
            "Sajikan panas"
        ],
        "waktu": "20 menit",
        "porsi": "3 orang"
    },
    "telur": {
        "resep": "Telur Dadar Sayuran",
        "bahan": ["telur 3 butir", "wortel parut", "daun bawang", "garam", "merica"],
        "langkah": [
            "Kocok telur dengan bumbu",
            "Tambahkan sayuran",
            "Goreng dalam wajan anti lengket",
            "Gulung dan sajikan"
        ],
        "waktu": "10 menit",
        "porsi": "2 orang"
    },
    "tahu": {
        "resep": "Tahu Goreng Krispi",
        "bahan": ["tahu putih 4 buah", "tepung terigu 3 sdm", "garam", "merica", "minyak goreng"],
        "langkah": [
            "Potong tahu dadu",
            "Lumuri tepung bumbu",
            "Goreng dalam minyak panas",
            "Tiriskan, sajikan dengan sambal"
        ],
        "waktu": "15 menit",
        "porsi": "3 orang"
    },
    "tempe": {
        "resep": "Tempe Orek Manis",
        "bahan": ["tempe 200g", "kecap manis 2 sdm", "bawang merah 3 butir", "cabai merah 2 buah"],
        "langkah": [
            "Potong tempe tipis memanjang",
            "Goreng hingga kering",
            "Tumis bumbu iris",
            "Masukkan tempe, beri kecap",
            "Aduk hingga meresap"
        ],
        "waktu": "20 menit",
        "porsi": "3 orang"
    },
    "jahe": {
        "resep": "Wedang Jahe Hangat",
        "bahan": ["jahe 3 ruas", "gula merah 2 sdm", "serai 1 batang", "air 500ml"],
        "langkah": [
            "Memarkan jahe dan serai",
            "Rebus dengan air",
            "Tambahkan gula merah",
            "Saring dan sajikan panas"
        ],
        "waktu": "15 menit",
        "porsi": "2 orang"
    },
    "kunyit": {
        "resep": "Nasi Kuning",
        "bahan": ["beras 2 cup", "kunyit 2 ruas", "santan 200ml", "serai", "daun salam"],
        "langkah": [
            "Rebus kunyit, ambil air kunyit",
            "Masak beras dengan air kunyit dan santan",
            "Tambahkan serai dan daun salam",
            "Masak hingga matang",
            "Cetak dan sajikan"
        ],
        "waktu": "40 menit",
        "porsi": "4 orang"
    },
    "kemiri": {
        "resep": "Bumbu Rendang Kemiri",
        "bahan": ["kemiri 5 butir", "bawang merah 8 butir", "cabai 10 buah", "jahe", "kunyit"],
        "langkah": [
            "Sangrai kemiri sebentar",
            "Haluskan semua bumbu",
            "Gunakan sebagai bumbu dasar masakan"
        ],
        "waktu": "15 menit",
        "porsi": "untuk 500g daging"
    },
    "serai": {
        "resep": "Ayam Sereh Bakar",
        "bahan": ["ayam 1 ekor", "serai 3 batang", "bawang putih", "kecap manis", "garam"],
        "langkah": [
            "Memarkan serai, campur bumbu",
            "Marinasi ayam minimal 1 jam",
            "Bakar sambil diolesi kecap",
            "Sajikan dengan lalapan"
        ],
        "waktu": "80 menit",
        "porsi": "4 orang"
    },
    "daun_jeruk": {
        "resep": "Opor Ayam Daun Jeruk",
        "bahan": ["ayam 1 ekor", "daun jeruk 5 lembar", "santan 400ml", "kemiri", "kunyit"],
        "langkah": [
            "Haluskan bumbu opor",
            "Tumis bumbu dengan serai dan daun jeruk",
            "Masukkan ayam",
            "Tuang santan, masak hingga matang"
        ],
        "waktu": "45 menit",
        "porsi": "4 orang"
    },
    "nasi": {
        "resep": "Nasi Goreng Special",
        "bahan": ["nasi putih 2 piring", "telur 2 butir", "bawang putih", "kecap manis", "sayuran"],
        "langkah": [
            "Tumis bawang putih",
            "Masukkan telur, orak-arik",
            "Tambahkan nasi",
            "Beri kecap dan bumbu",
            "Sajikan panas"
        ],
        "waktu": "15 menit",
        "porsi": "2 orang"
    },
    "mie": {
        "resep": "Mie Goreng Jawa",
        "bahan": ["mie telur 200g", "kol", "wortel", "telur 1 butir", "kecap manis", "bawang putih"],
        "langkah": [
            "Rebus mie, tiriskan",
            "Tumis bumbu dan sayuran",
            "Masukkan mie",
            "Beri kecap, garam, merica",
            "Sajikan panas"
        ],
        "waktu": "20 menit",
        "porsi": "2 orang"
    },
    "roti": {
        "resep": "Roti Bakar Selai Kacang",
        "bahan": ["roti tawar 4 lembar", "selai kacang 3 sdm", "mentega", "madu"],
        "langkah": [
            "Oles roti dengan mentega",
            "Bakar di atas wajan",
            "Oles selai kacang",
            "Teteskan madu, sajikan"
        ],
        "waktu": "10 menit",
        "porsi": "2 orang"
    },
    "singkong": {
        "resep": "Singkong Goreng Keju",
        "bahan": ["singkong 500g", "keju parut 50g", "garam", "minyak goreng"],
        "langkah": [
            "Kupas dan potong singkong",
            "Rebus dengan garam hingga empuk",
            "Goreng hingga keemasan",
            "Taburi keju parut, sajikan"
        ],
        "waktu": "35 menit",
        "porsi": "4 orang"
    },
    "ubi_jalar": {
        "resep": "Kolak Ubi Jalar",
        "bahan": ["ubi jalar 500g", "santan 400ml", "gula merah 150g", "daun pandan"],
        "langkah": [
            "Kupas dan potong ubi",
            "Rebus santan dengan gula dan pandan",
            "Masukkan ubi, masak hingga lunak",
            "Sajikan hangat"
        ],
        "waktu": "30 menit",
        "porsi": "4 orang"
    },
    "pisang": {
        "resep": "Pisang Goreng Crispy",
        "bahan": ["pisang kepok 5 buah", "tepung terigu 100g", "tepung beras 50g", "gula", "garam"],
        "langkah": [
            "Buat adonan tepung",
            "Celupkan pisang",
            "Goreng dalam minyak panas",
            "Sajikan dengan saus cokelat"
        ],
        "waktu": "20 menit",
        "porsi": "4 orang"
    },
    "mangga": {
        "resep": "Es Mangga Serut",
        "bahan": ["mangga 2 buah", "susu kental manis", "es serut", "sirup cocopandan"],
        "langkah": [
            "Kupas dan potong mangga",
            "Serut es, taruh dalam gelas",
            "Tata mangga di atasnya",
            "Tuang susu dan sirup"
        ],
        "waktu": "10 menit",
        "porsi": "2 orang"
    },
    "pepaya": {
        "resep": "Tumis Pepaya Muda",
        "bahan": ["pepaya muda 500g", "teri medan 50g", "bawang merah", "cabai hijau"],
        "langkah": [
            "Parut kasar pepaya muda",
            "Remas dengan garam, cuci bersih",
            "Tumis bumbu dan teri",
            "Masukkan pepaya, masak hingga layu"
        ],
        "waktu": "25 menit",
        "porsi": "3 orang"
    },
    "jeruk": {
        "resep": "Es Jeruk Segar",
        "bahan": ["jeruk 5 buah", "gula pasir 2 sdm", "air dingin 300ml", "es batu"],
        "langkah": [
            "Peras jeruk",
            "Campurkan dengan air dan gula",
            "Aduk hingga gula larut",
            "Tambahkan es batu"
        ],
        "waktu": "5 menit",
        "porsi": "2 orang"
    },
    "semangka": {
        "resep": "Jus Semangka Segar",
        "bahan": ["semangka 500g", "gula 1 sdm", "es batu", "jeruk nipis"],
        "langkah": [
            "Potong dan bersihkan biji semangka",
            "Blender semua bahan",
            "Saring, tambahkan es",
            "Sajikan dingin"
        ],
        "waktu": "5 menit",
        "porsi": "2 orang"
    },
    "tidak_diketahui": {
        "resep": "Tidak dapat mengidentifikasi bahan",
        "bahan": ["Pastikan gambar jelas dan cukup pencahayaan"],
        "langkah": [
            "Coba ambil gambar dari jarak lebih dekat",
            "Pastikan pencahayaan cukup",
            "Pastikan bahan terlihat jelas"
        ],
        "waktu": "-",
        "porsi": "-"
    }
}


def get_training_arrays():
    """Kembalikan array X (fitur RGB) dan y (label) untuk training."""
    X = np.array([[r, g, b] for (_, r, g, b) in TRAINING_DATA], dtype=np.float32)
    y = np.array([label for (label, _, _, _) in TRAINING_DATA])
    return X, y
