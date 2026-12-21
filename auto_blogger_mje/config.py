"""Configuration, English India RSS feeds, internal links, and anti-AI-cliché rules."""

SITE_NAME = "Manthan Jankari English"
SITE_URL = "https://en.manthanjankari.com"

GEMINI_TEXT_MODEL = "gemini-3.8-flash"
GEMINI_TEXT_FALLBACKS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-2.5-flash",
]
GEMINI_IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image",
]

DISCOVER_IMAGE_WIDTH = 1200
DISCOVER_IMAGE_HEIGHT = 675

MENU_CATEGORIES = [
    "India",
    "Finance",
    "Tech",
    "Auto",
    "Cricket",
    "Careers",
    "Entertainment",
    "Lifestyle",
]

NICHE_KEYWORDS = [
    "india", "delhi", "mumbai", "bengaluru", "rbi", "upi", "tax", "income tax", "epfo", "pf",
    "8th pay", "da hike", "credit card", "gold", "silver", "ipo", "nifty", "sensex", "fd", "loan",
    "5g", "smartphone", "iphone", "samsung", "oneplus", "redmi", "xiaomi", "realme", "jio", "airtel",
    "vi", "bsnl", "recharge", "whatsapp", "ai", "chatgpt", "gemini", "flipkart", "amazon", "cyber",
    "suv", "car", "bike", "scooter", "ev", "electric", "tata", "mahindra", "maruti", "hyundai",
    "ola", "ather", "fastag", "challan", "mileage",
    "cricket", "ipl", "wpl", "bcci", "virat", "kohli", "rohit", "dhoni", "bumrah", "gill",
    "tcs", "infosys", "wipro", "hiring", "layoff", "upsc", "ssc", "neet", "jee", "gate", "cat", "job",
    "ott", "netflix", "prime video", "jiohotstar", "box office", "bollywood", "movie", "series", "kpop", "k-pop", "kdrama", "k-drama", "bts", "blackpink", "stray kids", "seventeen", "newjeans", "korean drama",
    "visa", "passport", "vande bharat", "expressway", "weather", "imd", "aqi", "health", "fitness",
]

DIRECT_TECH_RSS_FEEDS = [
    "https://www.livemint.com/rss/money",
    "https://www.livemint.com/rss/technology",
    "https://www.livemint.com/rss/auto",
    "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",
    "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml",
    "https://www.hindustantimes.com/feeds/rss/tech/rssfeed.xml",
    "https://www.hindustantimes.com/feeds/rss/cricket/rssfeed.xml",
    "https://www.espncricinfo.com/rss/content/story/feeds/6.xml",
    "https://www.soompi.com/feed",
]

GOOGLE_NEWS_RSS_FEEDS = [
    "https://news.google.com/rss/search?q=India+policy+OR+Vande+Bharat+OR+visa+free+OR+IMD+weather+alert&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=RBI+OR+UPI+rule+OR+EPFO+OR+8th+Pay+Commission+OR+Income+Tax+India&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=5G+smartphone+India+OR+iPhone+price+drop+OR+Jio+Airtel+recharge+plan+OR+WhatsApp+feature&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=Tata+Mahindra+SUV+OR+electric+scooter+India+OR+FASTag+challan+rule&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=Team+India+playing+XI+OR+IPL+2026+OR+Virat+Kohli+OR+Rohit+Sharma&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=IT+hiring+India+OR+TCS+Infosys+OR+UPSC+SSC+NEET+exam+result&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=Netflix+Prime+Video+JioHotstar+OTT+release+India+OR+box+office+collection&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=K-pop+BTS+OR+BLACKPINK+OR+K-drama+Netflix+India+release&hl=en-IN&gl=IN&ceid=IN:en",
    "https://news.google.com/rss/search?q=health+fitness+sleep+diet+trends+India+OR+travel+lifestyle+India&hl=en-IN&gl=IN&ceid=IN:en",
]

GOOGLE_TRENDS_RSS_FEEDS = [
    "https://trends.google.com/trending/rss?geo=IN",
]

REDDIT_JSON_FEEDS = [
    "https://www.reddit.com/r/IndiaTech/hot.json?limit=15",
    "https://www.reddit.com/r/CarsIndia/hot.json?limit=15",
    "https://www.reddit.com/r/Cricket/hot.json?limit=15",
]

SOCIAL_KIT_TOOLS = {
    "general": [
        ("Latest India News", f"{SITE_URL}/search/label/India"),
        ("Personal Finance & Tax Updates", f"{SITE_URL}/search/label/Finance"),
        ("Tech, 5G Phones & AI Tools", f"{SITE_URL}/search/label/Tech"),
        ("Auto & EV Launches in India", f"{SITE_URL}/search/label/Auto"),
        ("Cricket & IPL Coverage", f"{SITE_URL}/search/label/Cricket"),
        ("Careers, IT Jobs & Exams", f"{SITE_URL}/search/label/Careers"),
        ("OTT Releases & Entertainment", f"{SITE_URL}/search/label/Entertainment"),
        ("Lifestyle & Health Guides", f"{SITE_URL}/search/label/Lifestyle"),
    ],
}

BANNED_AI_PHRASES = [
    "in today's fast-paced",
    "in today's digital",
    "in the ever-evolving",
    "delve into",
    "let's delve",
    "a testament to",
    "tapestry of",
    "game-changer",
    "game changer",
    "unlock the power",
    "unleash the power",
    "navigating the landscape",
    "whether you're a seasoned",
    "at the end of the day",
    "it's worth noting that",
    "it is worth noting",
    "in conclusion,",
    "to sum up,",
    "in summary,",
    "revolutionize the way",
    "elevate your",
    "take your .* to the next level",
    "buckle up",
    "without further ado",
    "dive right in",
    "moreover,",
    "furthermore,",
    "additionally,",
]
