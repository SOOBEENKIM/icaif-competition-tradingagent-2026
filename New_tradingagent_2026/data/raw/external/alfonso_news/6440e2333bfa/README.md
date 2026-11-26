---
license: mit
language:
- en
tags:
- finance
- sentiment-analysis
- nasdaq
- news
pretty_name: NAS-100 Financial News Sentiment
---

# NAS-100 Financial News Sentiment Dataset

This dataset contains sentiment analysis for NASDAQ-100 companies, extracted from daily news articles and evaluated using large language models.

## Dataset Fields
- **`hash`**: Unique identifier for the news article (string).
- **`ticker`**: Stock ticker symbol (e.g., AAPL, TSLA) (string).
- **`company`**: Name of the targeted company (string).
- **`query`**: Search query used to retrieve the article (string).
- **`rss_url`**: Original RSS feed or source URL (string).
- **`title`**: Title of the news article (string).
- **`from_date`**: Start date of the search window (YYYY-MM-DD) (string).
- **`to_date`**: End date of the search window (YYYY-MM-DD) (string).
- **`pub_date`**: Actual publication date of the article (YYYY-MM-DD) (string).
- **`long_s`**: Bullish/Long sentiment score [0.0, 1.0] (float32).
- **`short_s`**: Bearish/Short sentiment score [0.0, 1.0] (float32).
- **`confidence`**: Confidence score of the sentiment extraction model (float32).
- **`relevance`**: Relevance of the article to the specific company (float32).
- **`reasoning`**: Detailed reasoning provided by the model explaining the sentiment scores, highly valuable for Chain-of-Thought (CoT) fine-tuning (string).

## Data Coverage Map
The following chart shows the data density and coverage across years and tickers in this dataset build:

```text
======================================================================
  COVERAGE MAP - Years vs Tickers
======================================================================

  Ticker      2020    2021    2022    2023    2024    2025  Total
  ----------------------------------------------------------------
  AAPL      #####.  #####.  #####.  #####.  #####.  #####. 28,237
  ADBE      ###...  ###...  ###...  ###...  ###...  ####.. 19,905
  AMD       ###...  ####..  ####..  ##....  ##....  ##.... 16,349
  AMGN      #.....  #.....  #.....  #.....  #.....  #.....  4,282
  AMZN      ######  ######  ######  ######  ######  ####.. 29,366
  AVGO      #.....  #.....  #.....  #.....  #.....  #.....  4,903
  COST      #####.  ####..  ####..  ###...  ###...  ####.. 21,380
  CSCO      #.....  ##....  ##....  #.....  ##....  ##.... 11,004
  GOOGL     ####..  ####..  ####..  ###...  ###...  ####.. 22,318
  INTC      ####..  ####..  #####.  ####..  ####..  ####.. 23,636
  META      ###...  ####..  #####.  ####..  #####.  #####. 25,472
  MSFT      #####.  #####.  #####.  ####..  ####..  #####. 26,722
  NVDA      ####..  ####..  ####..  ###...  ####..  #####. 22,847
  PANW      #.....  #.....  #.....  #.....  #.....  #.....  4,711
  QCOM      ##....  ##....  ##....  #.....  ##....  ##.... 11,762
  REGN      #.....  #.....  #.....  #.....  #.....  #.....  3,541
  TSLA      #####.  #####.  #####.  ####..  #####.  ###### 27,721

  Total tickers: 17 | Years: 2020-2025
======================================================================
```
