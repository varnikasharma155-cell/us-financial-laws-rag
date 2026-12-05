import re

ACRONYM_MAP = {
    "FDIC": "Federal Deposit Insurance Corporation",
    "OCC": "Office of the Comptroller of the Currency",
    "SEC": "Securities and Exchange Commission",
    "CFTC": "Commodity Futures Trading Commission",
    "CFPB": "Consumer Financial Protection Bureau",
    "FINCEN": "Financial Crimes Enforcement Network",
    "BSA": "Bank Secrecy Act",
    "AML": "Anti-Money Laundering",
    "EFTA": "Electronic Fund Transfer Act",
    "SOX": "Sarbanes-Oxley Act",
    "FRB": "Federal Reserve Board",
    "NCUA": "National Credit Union Administration",
    "OFAC": "Office of Foreign Assets Control",
    "TILA": "Truth in Lending Act",
    "RESPA": "Real Estate Settlement Procedures Act",
    "FCRA": "Fair Credit Reporting Act",
    "FACTA": "Fair and Accurate Credit Transactions Act",
    "GLBA": "Gramm-Leach-Bliley Act",
    "FCPA": "Foreign Corrupt Practices Act",
}


def acronyms(query):
    replaced = query
    has_expansion = False
    query_upper = query.upper()
    for acronym, full_form in ACRONYM_MAP.items():
        if re.search(rf'\b{re.escape(acronym)}\b', query_upper):
            replaced = re.sub(rf'\b{re.escape(acronym)}\b', full_form, replaced, flags=re.IGNORECASE)
            has_expansion = True
    return replaced, has_expansion