# Sundial 입력 가족 순차 진단: 사이클63·65

1. **실제 실행:** 같은Sundial공개가중치/CPU/seed20261003/20samples를유지하고140개→280개관측입력,그다음rawprice→logprice/exp역변환만각각검증했다.2023H2동일125pairedorigin×30종목,진입과다음실제거래일첫open의예측경로별비율평균으로평가.모두2024이전순차자료이며공개모델pretraining중복은미확인.학습0/계좌0.

2. **같은기간비교:** 이는원점수진단이므로계좌수익률/Sharpe/MDD/turnover를생성하지않았다.실제계좌결과와혼동하지않는다.현행2024개발MG/MS/MC/B0/B1/B2계좌비교는cycles56_62보고서의동일비용표를참조한다.

| 설정 | 원점일수 | 평균rankIC | 10일block95%CI | top10−시장평균 |
|---|---:|---:|---|---:|
| raw140 |125|−0.009958|[−0.04703,+0.02381]|−0.02922%p|
| raw280 |125|−0.000831|[−0.03983,+0.03235]|+0.02205%p|
| log140 |125|−0.008776|[−0.04692,+0.02458]|−0.02312%p|

3. **예측력/노출:** raw280의상대개선은있지만평균IC가양수가아니며각설정CI는0을포함한다.노출·거래빈도를바꾸지않았고아직새계좌를돌리지않아노출효과나비용후우위를주장하지않는다.30종목행을독립표본으로사용하지않았다.동일날짜의paired차이에대한blockbootstrap도별도로계산했다:

```csv
cycle,model_id,metric,origin_days,paired_mean_difference,dayblock95low,dayblock95high
63_sundial_context_chronological_diagnostic,G1_context280,rank_ic,125,0.009126476984588116,-0.019734193548387093,0.03579701890989987
63_sundial_context_chronological_diagnostic,G1_context280,top10_vs_market,125,0.0005126755810951756,-0.00033027885150530223,0.0013978242882052468
65_sundial_logprice_chronological_diagnostic,G1_logprice140,rank_ic,125,0.001181757508342606,-0.0015759733036707383,0.004715817575083429
65_sundial_logprice_chronological_diagnostic,G1_logprice140,top10_vs_market,125,6.10134521092864e-05,-2.644744895580762e-05,0.00014963911355793887
```

4. **판정:** 사전조건(새meanIC>0/top10초과>0/두값모두raw140초과)에두설정모두미달.따라서64/66의2024성과계좌각4개는실행하지않았다.실패를기록하고다른입력가족D4의공동gap/body전이표현으로전환한다.모델가격출력을임의확대하거나비용·선별조건을낮추지않는다.

5. **현재상태:** IN_PROGRESS.현재D4의preflight/학습단계로이어지고있으며전체연구완료가아니다.필수사용자조치/실제접근차단없음.

## 실행량·인과성·보존

```csv
cycle,forecast_origin_calls,forecast_cap,sampling_batch_calls,sampling_cap,fits,accounts,eligibility
63_sundial_context_chronological_diagnostic,254,254,2540,2540,0,0,False
65_sundial_logprice_chronological_diagnostic,127,127,1270,1270,0,0,False
```

63:254/254origin,2540/2540샘플batch.65:127/127origin,1270/1270샘플batch;raw140비교군125원점은sample/input/checkpoint식별자를해시검증하여63캐시를재사용했다.샘플batch와샘플경로수/원점·독립성과실험수는별개다.각사이클180분/fit2/계좌36상한안의더작은등록한도모두준수.원래140→144,280→288padding은공식mask처리이며가짜관측이아니다.개별sample.npzSHA·inputSHA·context·targetmapping·seed/transform은predictions/*.json에기록했다.

rawfuture/체결proxy값nan·극값변조에서freshgeneration/score/allocator/action/target/numericweights불변PASS.실제로그는63/G1_raw140_causality.json,63/G1_context280_causality.json,65/G1_logprice140_causality.json.계획calendar/timestamp를고정한검증이며공식가용정책확인이아니다.원본bar시작종료/TZ/가격조정/available_at은여전히미확인.

코드 `experiments/continuous_research_v4_20261003/sundial_input_family.py --continue`;63/65completion존재시진단을재실행하지않는다.조건부64/66성과driver는미실행이며일부진행중단의경우별도복구등록이필요하다.실제바깥상태변경/외부수집/유료/등록/제출/외부메시지/LLM경쟁의사결정없음.
