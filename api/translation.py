"""Display and speech strings for the existing ASL template labels."""

from typing import Literal

OutputLanguage = Literal["en", "fr", "ar"]

TRANSLATIONS = {
    "bathroom": ("Toilettes", "دورة المياه"),
    "bye": ("Au revoir", "وداعًا"),
    "drink": ("Boire", "يشرب"),
    "eat": ("Manger", "يأكل"),
    "fine": ("Ça va", "أنا بخير"),
    "hello": ("Bonjour", "مرحبًا"),
    "help": ("Aide", "مساعدة"),
    "morning": ("Matin", "صباح"),
    "night": ("Nuit", "ليل"),
    "no": ("Non", "لا"),
    "please": ("S’il vous plaît", "من فضلك"),
    "sorry": ("Désolé", "آسف"),
    "stop": ("Arrêtez", "توقّف"),
    "thank_you": ("Merci", "شكرًا"),
    "water": ("Eau", "ماء"),
    "yes": ("Oui", "نعم"),
    "unknown": ("Signe non reconnu", "إشارة غير معروفة"),
}


def translate_label(label: str, language: OutputLanguage) -> str:
    if language == "en":
        return "Sign not recognized" if label == "unknown" else label.replace("_", " ").capitalize()
    return TRANSLATIONS[label][0 if language == "fr" else 1]
