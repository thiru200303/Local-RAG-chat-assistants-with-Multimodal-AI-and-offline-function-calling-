# function_tools.py
def calculate(expression):
    try:
        return eval(expression)
    except Exception as e:
        return str(e)

# function_tools.py

from datetime import datetime
import random

def get_local_time():
    now = datetime.now()
    return f"🕒 Local time: {now.strftime('%Y-%m-%d %H:%M:%S')}"

def get_mock_weather(city: str = "your area") -> str:
    weather_options = ["Sunny", "Cloudy", "Rainy", "Windy", "Stormy"]
    temp = random.randint(20, 35)
    humidity = random.randint(40, 80)

    return (f"🌤️ Weather in {city.title()} (Offline Mode):\n"
            f"- Description: {random.choice(weather_options)}\n"
            f"- Temperature: {temp}°C\n"
            f"- Humidity: {humidity}%")

