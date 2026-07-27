# 接线说明（原型参考）

- 雷达 UART：GPIO17 / GPIO18
- OLED I2C：GPIO8 / GPIO9
- SHT30 I2C：GPIO1 / GPIO2
- INMP441 I2S：GPIO4 / GPIO5 / GPIO6
- MQ135 数字输出：GPIO16
- 蜂鸣器：GPIO15
- WS2812：GPIO48

所有模块需要共地。接线前请核对供电电压和逻辑电平；雷达、气体模块和 RGB 灯的实际供电方式须经实物测试确认。
