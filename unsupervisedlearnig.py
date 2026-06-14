from collections import defaultdict, Counter
import matplotlib.pyplot as plt

# =========================================
# DATA RIWAYAT PEMUTARAN USER
# =========================================

play_history = [
    ["backburner", "losing us", "multo"],
    ["multo", "losing us"],
    ["1000x", "kita usahakan rumah itu"],
    ["sency", "hoRRReg"],
    ["backburner", "multo", "moth to a flame"],
    ["backburner", "losing us"],
    ["mejikuhibiniu", "sency", "so asu"],
    ["sency", "mejikuhibiniu"],
    ["kota ini tak sama tanpamu", "1000x", "bergema sampai selamanya"],
    ["bergema sampai selamanya", "1000x"],
    ["backburner", "losing us", "so asu", "hoRRReg"],
    ["moonwalkin", "FaSHioN", "face time"],
    ["rewrite the stars", "back to friends", "august"],
    ["august", "backburner", "heather"],
    ["backburner", "moth to a flame"],
    ["multo", "backburner", "heather"]
]

# =========================================
# MEMBUAT POLA LAGU BERIKUTNYA
# =========================================

next_song = defaultdict(list)

for session in play_history:

    for i in range(len(session) - 1):

        current_song = session[i]
        next_played = session[i + 1]

        next_song[current_song].append(next_played)

# =========================================
# FUNGSI REKOMENDASI
# =========================================

def recommend(song):

    if song not in next_song:
        return []

    counter = Counter(next_song[song])

    recommendations = counter.most_common()

    return recommendations

# =========================================
# TEST
# =========================================

song_input = "backburner"

result = recommend(song_input)

print(f"\nJika user memutar '{song_input}'")
print("Maka lagu berikut yang sering diputar:\n")

for song, total in result:
    print(f"{song} -> {total} kali")

# =========================================
# VISUALISASI GRAFIK
# =========================================

songs = [song for song, total in result]
counts = [total for song, total in result]

plt.figure(figsize=(7,5))

plt.bar(songs, counts)

plt.title(f"Rekomendasi Lagu Setelah '{song_input}'")
plt.xlabel("Lagu Berikutnya")
plt.ylabel("Jumlah Diputar")

plt.show()