# -*- coding: utf-8 -*-
"""Weather lookup (QWeather / Open-Meteo)."""
from __future__ import annotations

from audio_io import _load_prefs, _save_prefs
from config_env import HTTP_BACKEND_OK, QWEATHER_KEY, requests

# ============ 天气：城市解析 & 查询 ============
def _qweather_lookup_city(city: str):
    """和风城市查询，返回 (name, lat, lon) 或 None"""
    if not QWEATHER_KEY: return None
    if not HTTP_BACKEND_OK: return None
    try:
        url = "https://geoapi.qweather.com/v2/city/lookup"
        params = {"key": QWEATHER_KEY, "location": city}
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()
        if data.get("code") == "200" and data.get("location"):
            loc = data["location"][0]
            name = loc["name"]
            lat = float(loc["lat"]); lon = float(loc["lon"])
            return name, lat, lon
    except Exception:
        pass
    return None

def _openmeteo_lookup_city(city: str):
    """Open-Meteo geocoding，返回 (name, lat, lon) 或 None"""
    if not HTTP_BACKEND_OK: return None
    try:
        url = "https://geocoding-api.open-meteo.com/v1/search"
        r = requests.get(url, params={"name": city, "count": 1, "language": "zh"}, timeout=8)
        r.raise_for_status()
        data = r.json()
        if data.get("results"):
            g = data["results"][0]
            name = g.get("name")
            lat = float(g["latitude"]); lon = float(g["longitude"])
            return name, lat, lon
    except Exception:
        pass
    return None

def resolve_city(city: str):
    """优先QWeather解析；失败则Open-Meteo"""
    city = city.strip()
    if not city: return None
    res = _qweather_lookup_city(city)
    if res: return res
    return _openmeteo_lookup_city(city)

def _qweather_now(lat, lon):
    """和风实时天气，返回中文一句话"""
    if not QWEATHER_KEY: return None
    if not HTTP_BACKEND_OK: return None
    try:
        url = "https://devapi.qweather.com/v7/weather/now"
        params = {"key": QWEATHER_KEY, "location": f"{lon:.4f},{lat:.4f}", "lang": "zh"}
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        j = r.json()
        if j.get("code") == "200":
            now = j["now"]
            txt = now["text"]
            temp = now["temp"]
            hum = now["humidity"]
            wind = now["windDir"]
            return f"{txt}，{temp}度，湿度{hum}%，{wind}。"
    except Exception:
        pass
    return None

def _openmeteo_now(lat, lon):
    """Open-Meteo 实时天气（以温度/体感为主）"""
    if not HTTP_BACKEND_OK: return None
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "current": ["temperature_2m","apparent_temperature","relative_humidity_2m","is_day"]
        }
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        cur = r.json().get("current")
        if cur:
            t = cur.get("temperature_2m")
            ta = cur.get("apparent_temperature")
            rh = cur.get("relative_humidity_2m")
            is_day = cur.get("is_day")
            day = "白天" if is_day else "夜间"
            return f"{day}，气温{t}℃，体感{ta}℃，湿度{rh}%。"
    except Exception:
        pass
    return None

def get_weather_sentence(city_hint: str = None) -> str:
    """
    返回一句中文天气话术。
    - 有城市记忆就用记忆；没有就用用户给的 city_hint；再没有就返回空。
    """
    prefs = _load_prefs()
    name = None; lat = lon = None
    if "weather_city" in prefs:
        name = prefs["weather_city"]["name"]
        lat = prefs["weather_city"]["lat"]
        lon = prefs["weather_city"]["lon"]
    elif city_hint:
        res = resolve_city(city_hint)
        if res:
            name, lat, lon = res
            prefs["weather_city"] = {"name": name, "lat": lat, "lon": lon}
            _save_prefs(prefs)
        else:
            return ""

    if name is None:
        return ""

    sent = _qweather_now(lat, lon) if QWEATHER_KEY else None
    if not sent:
        sent = _openmeteo_now(lat, lon)
    if not sent:
        return ""
    return f"{name}当前{sent}"

