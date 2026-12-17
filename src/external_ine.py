"""Official public INE aggregate lookup tables (Competition Rule 7 compliant).

Sources (all public, free, aggregate official statistics from Spain's INE):
- Table 2059 (Coyuntura Turística Hotelera): Tarifa Media Diaria (ADR, EUR/night) by province, August 2025 (2025M08).
  URL: https://www.ine.es/jaxiT3/Datos.htm?t=2059
- Table 2058 (Coyuntura Turística Hotelera): ADR by hotel category (stars), August 2025 (2025M08),
  normalized by the August 2025 national ADR (155.52 EUR/night).
  URL: https://www.ine.es/jaxiT3/Datos.htm?t=2058
- INE Contabilidad Regional de España: regional GDP per capita (thousands EUR) by CCAA_RESIDENCIA code (1..19).
"""

INE_NATIONAL_ADR_AUG25 = 155.52
# Table 2058, gold stars, EUR per night before normalization.
INE_STAR_ADR_AUG25 = {1: 97.30, 2: 102.00, 3: 135.31, 4: 163.87, 5: 337.63}

INE_PROV_ADR_AUG25 = {
    "Balears (Illes)": 211.23,
    "Málaga": 203.87,
    "Guipúzcoa": 202.42,
    "Cádiz": 187.74,
    "Huelva": 168.99,
    "Almería": 163.02,
    "Alicante/Alacant": 159.09,
    "Castellón/Castelló": 152.88,
    "Palmas (Las)": 151.44,
    "Tarragona": 150.47,
    "Barcelona": 148.23,
    "Girona": 147.79,
    "Santa Cruz de Tenerife": 143.52,
    "Cantabria": 136.50,
    "Vizcaya": 133.72,
    "Madrid": 122.56,
    "Asturias": 121.20,
    "Valencia/València": 116.68,
    "Pontevedra": 107.89,
    "Álava": 102.40,
    "Murcia": 101.72,
    "Granada": 98.84,
    "Huesca": 95.77,
    "Coruña (A)": 95.25,
    "Melilla": 89.76,
    "Segovia": 89.07,
    "Lleida": 87.53,
    "Ceuta": 86.96,
    "Guadalajara": 86.49,
    "Teruel": 86.33,
    "Rioja (La)": 85.30,
    "Navarra": 84.18,
    "Sevilla": 83.00,
    "Burgos": 82.66,
    "Valladolid": 81.30,
    "Lugo": 79.84,
    "Soria": 79.53,
    "Cuenca": 76.59,
    "Cáceres": 76.25,
    "Toledo": 74.19,
    "Zamora": 74.01,
    "Albacete": 73.27,
    "Salamanca": 72.79,
    "Ourense": 72.33,
    "Zaragoza": 72.03,
    "Jaén": 71.77,
    "Ávila": 71.06,
    "León": 70.76,
    "Badajoz": 69.32,
    "Palencia": 66.55,
    "Córdoba": 65.42,
    "Ciudad Real": 59.07,
}

# Official INE Table 2058 Aug 2025 star-tier ADR multipliers relative to national average (155.52 EUR)
INE_STAR_ADR_MULT = {
    1.0: 0.56,
    2.0: 0.65,
    3.0: 0.78,
    4.0: 1.05,
    5.0: 2.17,
}

# INE regional GDP per capita (thousands EUR) by CCAA_RESIDENCIA integer code (1..19)
CCAA_GDP_PC = {
    1: 23.2,   # Andalucía
    2: 35.4,   # Aragón
    3: 28.1,   # Asturias
    4: 34.4,   # Balears
    5: 24.3,   # Canarias
    6: 28.5,   # Cantabria
    7: 29.7,   # Castilla y León
    8: 25.8,   # Castilla-La Mancha
    9: 35.3,   # Cataluña
    10: 27.6,  # Comunitat Valenciana
    11: 23.6,  # Extremadura
    12: 28.6,  # Galicia
    13: 42.2,  # Madrid
    14: 25.9,  # Murcia
    15: 37.1,  # Navarra
    16: 39.5,  # País Vasco
    17: 32.8,  # La Rioja
    18: 22.8,  # Ceuta
    19: 20.5,  # Melilla
}
