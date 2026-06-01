import requests
import time
import os
from pymongo import MongoClient, errors

app_id = 3321460
cursor_path = "data/cursor.txt"

client = MongoClient("mongodb+srv://dewayu:password@steam-reviews.0jq0laa.mongodb.net/")
db = client["steam_reviews_db"]
collection = db["raw_data"]

# Sinkronisasi ID
print("Sedang menyinkronkan ID ulasan dari MongoDB...")
try:
    existing_ids = set(doc["recommendationid"] for doc in collection.find({}, {"recommendationid": 1}))
    print(f"Selesai! {len(existing_ids)} ID unik berhasil dimuat ke memori.")
except Exception as e:
    print(f"Gagal memuat ID: {e}")
    existing_ids = set()

# Load cursor
if os.path.exists(cursor_path):
    with open(cursor_path, "r") as f:
        cursor = f.read().strip()
    print(f"Melanjutkan dari cursor: {cursor}")
else:
    cursor = "*"
    print("Memulai pengambilan data dari awal...")

params = {
    "json": 1,
    "cursor": cursor,             
    "num_per_page": 100,           
    "filter": "all",               
    "language": "all",             
    "review_type": "all",          
    "purchase_type": "all",        
    "day_range": 365,              
}

total_new_saved = 0

# Loop collection 
print("\n=== STARTING COLLECTION ===")

while True:
    try:
        response = requests.get(
            f"https://store.steampowered.com/appreviews/{app_id}",
            params=params,
            timeout=15
        )

        if response.status_code != 200:
            print(f"Error API: Status Code {response.status_code}. Menunggu 30 detik...")
            time.sleep(30)
            continue

        data = response.json()
        if data.get("success") != 1:
            print("Steam API gagal memberikan respon.")
            break

        reviews = data.get("reviews", [])
        if not reviews:
            print("Tidak ada ulasan lagi yang ditemukan.")
            break

        # Filter duplikat di sisi Python
        batch_to_insert = []
        for r in reviews:
            rid = r["recommendationid"]
            if rid not in existing_ids:
                batch_to_insert.append(r)
                existing_ids.add(rid)

        # Simpan ke MongoDB jika ada data baru
        if batch_to_insert:
            try:
                collection.insert_many(batch_to_insert, ordered=False)
                count = len(batch_to_insert)
                total_new_saved += count
                print(f"Berhasil simpan: +{count} ulasan baru | Total Sesi Ini: {total_new_saved}")
            except errors.BulkWriteError as bwe:
                inserted = bwe.details['nInserted']
                total_new_saved += inserted
                print(f"Beberapa duplikat terdeteksi di DB. Berhasil tambah: +{inserted}")
        else:
            print("Halaman ini berisi data yang sudah ada (Skipped).")

        # Update Cursor
        new_cursor = data.get("cursor", None)
        if not new_cursor or new_cursor == params["cursor"]:
            print("Kursor mencapai akhir atau berulang. Proses selesai.")
            break

        params["cursor"] = new_cursor

        # Simpan cursor ke file lokal
        with open(cursor_path, "w") as f:
            f.write(new_cursor)

        time.sleep(1.5)

    except Exception as e:
        print(f"Terjadi kendala: {e}")
        time.sleep(10)
        continue

print("\n=== PROSES SELESAI ===")
print(f"Total ulasan unik di database sekarang: {collection.count_documents({})}")