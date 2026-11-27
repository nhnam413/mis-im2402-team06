"""MySQL persistence for Jollibee demo. No external network/API needed."""
from __future__ import annotations
import json
import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')


def connect(database: bool = True):
    import pymysql
    opts = dict(host=os.getenv('MYSQL_HOST','127.0.0.1'), port=int(os.getenv('MYSQL_PORT','3306')),
                user=os.getenv('MYSQL_USER','root'), password=os.getenv('MYSQL_PASSWORD',''),
                charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor, autocommit=False,
                connect_timeout=5)
    if database: opts['database'] = os.getenv('MYSQL_DATABASE','jollibee_chatbot')
    return pymysql.connect(**opts)


def setup():
    name = os.getenv('MYSQL_DATABASE','jollibee_chatbot')
    if not name.replace('_','').isalnum():
        raise ValueError('MYSQL_DATABASE chỉ được chứa chữ, số và dấu gạch dưới.')
    c = connect(False)
    try:
        with c.cursor() as cur:
            cur.execute(f'CREATE DATABASE IF NOT EXISTS `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci')
        c.commit()
    finally: c.close()
    c = connect()
    try:
        with c.cursor() as cur:
            cur.execute('''CREATE TABLE IF NOT EXISTS knowledge_items (
                id VARCHAR(160) PRIMARY KEY,
                source_kind VARCHAR(24) NOT NULL,
                title TEXT NOT NULL,
                category VARCHAR(200) NOT NULL DEFAULT '',
                content LONGTEXT NOT NULL,
                payload LONGTEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_source_kind (source_kind)
            ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci''')
            cur.execute('''CREATE TABLE IF NOT EXISTS chat_logs (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                asked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                question TEXT NOT NULL,
                answer_preview TEXT NOT NULL,
                topic VARCHAR(40) NOT NULL,
                outcome VARCHAR(30) NOT NULL,
                route VARCHAR(40) NOT NULL,
                INDEX idx_asked_at (asked_at), INDEX idx_topic (topic), INDEX idx_outcome (outcome)
            ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci''')
        c.commit()
    finally: c.close()


def import_if_empty():
    """One-time initial import; never overwrite edits already made in MySQL."""
    c = connect()
    try:
        with c.cursor() as cur:
            cur.execute('SELECT COUNT(*) AS n FROM knowledge_items')
            if cur.fetchone()['n']:
                return 0
            n=0
            for kind, filename in [('knowledge','knowledge_base.jsonl'),('promotion','promotions.jsonl')]:
                path=ROOT/'data'/filename
                if not path.exists(): continue
                for line in path.read_text(encoding='utf-8').splitlines():
                    if not line.strip(): continue
                    obj=json.loads(line)
                    uid=str(obj.get('id') or f'{kind}-{n}')[:160]
                    title=str(obj.get('title',''))
                    category=str(obj.get('category',''))[:200]
                    content=str(obj.get('content') or obj.get('description') or '')
                    cur.execute('''INSERT INTO knowledge_items (id,source_kind,title,category,content,payload)
                                   VALUES (%s,%s,%s,%s,%s,%s)''',
                                (uid,kind,title,category,content,json.dumps(obj,ensure_ascii=False)))
                    n+=1
        c.commit()
        return n
    except:
        c.rollback(); raise
    finally: c.close()


def list_items(kind='knowledge', search='', limit=500):
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('''SELECT id,source_kind,title,category,content,updated_at
                        FROM knowledge_items WHERE source_kind=%s AND (title LIKE %s OR category LIKE %s)
                        ORDER BY title LIMIT %s''',(kind,f'%{search}%',f'%{search}%',int(limit)))
            return cur.fetchall()
    finally:c.close()


def get_item(uid):
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('SELECT * FROM knowledge_items WHERE id=%s',(uid,))
            return cur.fetchone()
    finally:c.close()


def upsert(uid,kind,title,category,content):
    if kind not in ('knowledge','promotion'):raise ValueError('Loại dữ liệu không hợp lệ')
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('SELECT payload FROM knowledge_items WHERE id=%s',(uid,))
            existing=cur.fetchone()
            data=json.loads(existing['payload']) if existing else {'id':uid,'type':'faq' if kind=='knowledge' else 'promotion'}
            data.update({'id':uid,'title':title,'category':category})
            if kind=='knowledge':
                data['content']=content
                data.setdefault('label','faq')
                data.setdefault('source_url','')
            else:
                data['description']=content
                data.setdefault('source_url','')
                data.setdefault('start_date','')
                data.setdefault('end_date','')
                data.setdefault('verified_dates',False)
            cur.execute('''INSERT INTO knowledge_items(id,source_kind,title,category,content,payload)
                  VALUES(%s,%s,%s,%s,%s,%s)
                  ON DUPLICATE KEY UPDATE title=VALUES(title), category=VALUES(category),
                  content=VALUES(content), payload=VALUES(payload)''',
                  (uid,kind,title,category,content,json.dumps(data,ensure_ascii=False)))
        c.commit()
    except:c.rollback();raise
    finally:c.close()
    export_cache()


def delete_item(uid):
    c=connect()
    try:
        with c.cursor() as cur:cur.execute('DELETE FROM knowledge_items WHERE id=%s',(uid,))
        c.commit()
    except:c.rollback();raise
    finally:c.close()
    export_cache()


def export_cache():
    """MySQL is editable source of truth; JSONL is rebuilt search cache for existing bot."""
    c=connect()
    try:
        with c.cursor() as cur:
            for kind,filename in [('knowledge','knowledge_base.jsonl'),('promotion','promotions.jsonl')]:
                cur.execute('SELECT payload FROM knowledge_items WHERE source_kind=%s ORDER BY id',(kind,))
                lines=[json.dumps(json.loads(row['payload']),ensure_ascii=False) for row in cur.fetchall()]
                target=ROOT/'data'/filename
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_suffix('.jsonl.tmp')
                tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
                tmp.replace(target)
    finally:c.close()


def detect_topic(question):
    from .step_02_chatbot import normalize_key
    q=normalize_key(question)
    for topic, needles in [
        ('Khuyến mãi',('khuyen mai','uu dai','giam gia')),
        ('Combo',('combo',)),('Giá món',('gia bao nhieu','bao nhieu tien','duoi ','ngan sach')),
        ('Thực đơn',('thuc don','menu','mon an','ga ran','ga gion','mi y','burger','com ga')),
        ('Cửa hàng',('cua hang','chi nhanh','mo cua','dia chi')),
        ('Dịch vụ',('sinh nhat','giao hang','dat hang'))]:
        if any(x in q for x in needles):return topic
    return 'Khác'


def detect_outcome(route, text):
    """Heuristic triage, not a verified correctness metric."""
    from .step_02_chatbot import normalize_key
    r=str(route or '').lower(); t=normalize_key(text)
    uncertainty=('chua xac minh','chua co du','chua du thong tin','chua tim thay',
                 'khong co thong tin','muon hoi cua hang o','khong du thong tin')
    if r in {'no_evidence','fallback','out_of_scope'} or any(x in t for x in uncertainty):
        return 'can_xem_lai'
    return 'co_phan_hoi'


def write_chat(question, answer, route):
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('''INSERT INTO chat_logs(question,answer_preview,topic,outcome,route)
                           VALUES(%s,%s,%s,%s,%s)''',
                        (question[:2000],str(answer)[:1500],detect_topic(question),detect_outcome(route,answer),str(route)[:40]))
        c.commit()
    except:c.rollback();raise
    finally:c.close()


def summary():
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('SELECT COUNT(*) AS n FROM chat_logs'); total=cur.fetchone()['n']
            cur.execute("SELECT COUNT(*) AS n FROM chat_logs WHERE outcome='can_xem_lai'"); review=cur.fetchone()['n']
            cur.execute('SELECT topic,COUNT(*) AS n FROM chat_logs GROUP BY topic ORDER BY n DESC'); topics=cur.fetchall()
            cur.execute("SELECT id,asked_at,question,answer_preview,topic FROM chat_logs WHERE outcome='can_xem_lai' ORDER BY asked_at DESC LIMIT 100"); pending=cur.fetchall()
            cur.execute('SELECT COUNT(*) AS n FROM knowledge_items'); docs=cur.fetchone()['n']
            return {'total':total,'review':review,'topics':topics,'pending':pending,'docs':docs}
    finally:c.close()


def export_logs_csv():
    import csv,io
    c=connect()
    try:
        with c.cursor() as cur:
            cur.execute('SELECT id,asked_at,question,answer_preview,topic,outcome,route FROM chat_logs ORDER BY id DESC')
            rows=cur.fetchall()
    finally:c.close()
    output=io.StringIO(); writer=csv.writer(output)
    writer.writerow(['id','asked_at','question','answer_preview','topic','outcome','route'])
    for row in rows:writer.writerow([str(row[k]) for k in ['id','asked_at','question','answer_preview','topic','outcome','route']])
    return output.getvalue().encode('utf-8-sig')
