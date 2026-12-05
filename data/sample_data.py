from typing import List, Dict, Any

CATALOG_ITEMS: List[Dict[str, Any]] = [
    {
        "sku": "SM-A55-5G",
        "title": "Samsung Galaxy A55 5G (Awesome Iceblue, 8GB RAM, 128GB)",
        "brand": "Samsung",
        "category": "product",
        "price": 24999,
        "rating": 4.4,
        "specs": "Exynos 1480 processor, 6.6-inch 120Hz Super AMOLED, 50MP OIS triple camera, 5000mAh battery, 25W fast charging, IP67 water resistance.",
        "reviews_summary": "Users praise display quality, build, and battery life; minor complaints about no charger in the box."
    },
    {
        "sku": "OP-CE4-5G",
        "title": "OnePlus Nord CE 4 5G (Dark Chrome, 8GB RAM, 128GB)",
        "brand": "OnePlus",
        "category": "product",
        "price": 22999,
        "rating": 4.5,
        "specs": "Snapdragon 7 Gen 3, 6.7-inch 120Hz Fluid AMOLED, 50MP Sony LYT-600 OIS camera, 5500mAh battery, 100W SUPERVOOC charger included.",
        "reviews_summary": "Customers love ultra-fast 100W charging and smooth gaming performance; camera in low light is average."
    },
    {
        "sku": "RM-N13P-5G",
        "title": "Redmi Note 13 Pro 5G (Arctic White, 8GB RAM, 256GB)",
        "brand": "Xiaomi",
        "category": "product",
        "price": 19999,
        "rating": 4.2,
        "specs": "Snapdragon 7s Gen 2, 6.67-inch 1.5K AMOLED 120Hz, 200MP OIS main camera, 5100mAh battery, 67W turbo charging.",
        "reviews_summary": "Strong daylight camera details and sharp display under 20k; pre-installed apps require cleanup."
    },
    {
        "sku": "IQ-Z9-5G",
        "title": "iQOO Z9 5G (Brushed Green, 8GB RAM, 128GB)",
        "brand": "iQOO",
        "category": "product",
        "price": 17999,
        "rating": 4.3,
        "specs": "MediaTek Dimensity 7200, 6.67-inch 120Hz AMOLED, 50MP Sony IMX882 OIS camera, 5000mAh battery, 44W FlashCharge.",
        "reviews_summary": "Best gaming performance and battery backup under 18k; ultrawide camera is missing."
    },
    {
        "sku": "MT-G85-5G",
        "title": "Motorola G85 5G (Olive Green, 8GB RAM, 128GB)",
        "brand": "Motorola",
        "category": "product",
        "price": 16999,
        "rating": 4.1,
        "specs": "Snapdragon 6s Gen 3, 6.67-inch curved pOLED 120Hz, 50MP Sony LYTIA 600 OIS, 5000mAh battery, 33W TurboPower, clean Android UI.",
        "reviews_summary": "Clean bloat-free software and curved display feel premium; moderate gaming performance."
    }
]

POLICY_DOCS: List[Dict[str, Any]] = [
    {
        "sku": "POL-RET-01",
        "title": "7-Day Service Center Replacement Policy for Smartphones",
        "brand": "Policy",
        "category": "policy",
        "price": 0,
        "rating": 5.0,
        "specs": "Smartphones are eligible for free replacement within 7 days of delivery only for manufacturing defects, dead-on-arrival units, or physical transit damage reported within 48 hours. Brand service center defect verification report is mandatory.",
        "reviews_summary": "Opened boxes without hardware defects are non-returnable."
    },
    {
        "sku": "POL-WAR-02",
        "title": "Manufacturer Warranty & Accessories Coverage",
        "brand": "Policy",
        "category": "policy",
        "price": 0,
        "rating": 5.0,
        "specs": "All new smartphones include a 1-year brand warranty on the handset and 6 months warranty on in-box accessories (charger, cable). Liquid damage and cracked screens are excluded unless covered by Accidental Damage Protection.",
        "reviews_summary": "Keep digital invoice for warranty claims at authorized service centers."
    }
]
