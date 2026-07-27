# 数据协议

公开数据字段不包含设备身份或用户信息。

- `radarstatus`：`#heart#breath#distance#bodyMove#presence#valid#`
- `breathwave`：呼吸微动趋势序列
- `heartwave`：心率微动趋势序列
- `noiselevel`：`#noiseDb#noiseLevel#`
- `crystatus`：`#cryDetected#confidence#noiseDb#`
- `envstatus`：`#tempC_x10#humidity_x10#mq135Alert#airLevel#`

当 `valid=0`、目标缺失、波形不稳定或数据超时时，客户端应显示“数据不足”，不应把旧数据或空值解释为正常状态。
