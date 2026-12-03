import hashlib
import mysql.connector
import pandas as pd

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",          # Default XAMPP MySQL password is empty
    "database": "smart_attendance_db",
    "port": 3306,
}

def get_conn():
    return mysql.connector.connect(**DB_CONFIG)

def hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def fetch_df(query: str, params=None) -> pd.DataFrame:
    conn = get_conn()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(query, params or ())
        rows = cur.fetchall()
        return pd.DataFrame(rows)
    finally:
        conn.close()

def fetch_all(query: str, params=None) -> list:
    conn = get_conn()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(query, params or ())
        return cur.fetchall()
    finally:
        conn.close()

def fetch_one(query: str, params=None):
    conn = get_conn()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(query, params or ())
        return cur.fetchone()
    finally:
        conn.close()

def execute(query: str, params=None):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(query, params or ())
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()

def execute_many(query: str, params_list: list):
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.executemany(query, params_list)
        conn.commit()
    finally:
        conn.close()