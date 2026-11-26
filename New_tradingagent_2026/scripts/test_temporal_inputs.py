"""미래정보·미국 거래시간·재무 정정·뉴스 공백 경계 검사."""
import sqlite3
import sys
import unittest
from datetime import datetime,timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from temporal_data import archived_availability,day_upper_bound,utc_time
from competition_data import calendar_tables,news_asof,facts_asof


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sessions,cls.rounds=calendar_tables()

    def test_dst_shift(self):
        r=self.rounds
        before=r.loc[r.session.eq("2024-03-08")&r.number.eq(1)].iloc[0]
        after=r.loc[r.session.eq("2024-03-11")&r.number.eq(1)].iloc[0]
        self.assertEqual(before.execution_time.hour,14)
        self.assertEqual(after.execution_time.hour,13)

    def test_mourning_holiday_and_early_close(self):
        self.assertNotIn("2025-01-09",set(self.sessions.session))
        early=self.rounds.loc[self.rounds.session.eq("2024-11-29")]
        self.assertEqual(early.number.tolist(),[1,2,3,4])
        self.assertTrue((early.execution_time<early.close_time).all())
        monday=self.rounds.loc[self.rounds.session.eq("2024-12-02")&self.rounds.number.eq(1)].iloc[0]
        self.assertEqual(monday.opens_at,pd.Timestamp("2024-11-29T17:40:00Z"))

    def test_bar_end_not_start(self):
        bar_start=pd.Timestamp("2026-10-08T14:00:00Z")
        deadline=pd.Timestamp("2026-10-08T14:25:00Z")
        self.assertLess(bar_start,deadline)
        self.assertGreater(bar_start+pd.Timedelta(minutes=45),deadline)

    def test_unknown_timezone_not_guessed(self):
        with self.assertRaises(ValueError):
            utc_time("2021-01-01T12:00:00")
        with self.assertRaises(ValueError):
            archived_availability("2021-01-01T12:00:00","2021-01-01T11:00:00Z")
        with self.assertRaises(ValueError):
            archived_availability("2021-01-01T10:00:00","2021-01-01T11:00:00Z","2022-01-01T12:00:00")

    def test_date_only_is_delayed(self):
        self.assertEqual(day_upper_bound("2021-01-01","2021-01-03").isoformat(),"2021-01-05T00:00:00+00:00")

    def test_news_exact_deadline_and_empty_fallback(self):
        db=sqlite3.connect(":memory:")
        db.row_factory=sqlite3.Row
        db.executescript('''CREATE TABLE news(id TEXT,source TEXT,url TEXT,title TEXT,body TEXT,published_at INT,published_date TEXT,captured_at INT,available_at INT,precision TEXT,strict_eligible INT,evidence TEXT,source_ref TEXT);
        CREATE TABLE news_tickers(id TEXT,ticker TEXT);''')
        cutoff="2026-10-08T14:25:00+00:00"
        ts=int(utc_time(cutoff).timestamp())
        for name,stamp,strict in [("과거",ts-1,1),("마감",ts,1),("미래",ts+1,1),("날짜자료",ts-1,0)]:
            db.execute("INSERT INTO news VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",(name,"합성 검사",name,name,None,stamp,"2026-10-08",stamp,stamp,"초",strict,"합성 검사",None))
            db.execute("INSERT INTO news_tickers VALUES (?,?)",(name,"AAPL"))
        self.assertEqual([x["title"] for x in news_asof(db,"AAPL",cutoff)],["과거"])
        self.assertEqual(len(news_asof(db,"AAPL",cutoff,"lagged")),2)
        self.assertEqual(news_asof(db,"MSFT",cutoff),[])
        db.close()

    def test_future_financial_restatement_excluded(self):
        db=sqlite3.connect(":memory:")
        db.row_factory=sqlite3.Row
        db.execute("CREATE TABLE facts(id TEXT,ticker TEXT,taxonomy TEXT,concept TEXT,unit TEXT,period_start TEXT,period_end TEXT,accession TEXT,filed TEXT,available_at INT,value REAL,payload TEXT)")
        boundary=int(utc_time("2022-02-01T00:00:00Z").timestamp())
        for name,stamp,value in [("최초",boundary-86400,100),("정정",boundary+86400,150)]:
            db.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",(name,"AAPL","us-gaap","Assets","USD",None,"2021-12-31",name,"2022-01-31",stamp,value,None))
        rows=facts_asof(db,"AAPL","2022-02-01T00:00:00Z")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["value"],100)
        self.assertEqual(facts_asof(db,"AAPL","2022-02-03T00:00:00Z")[0]["value"],150)
        db.close()


if __name__=="__main__":
    unittest.main()
