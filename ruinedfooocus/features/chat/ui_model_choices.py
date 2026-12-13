"""Translate catalogue captions without mutating cached records or wire values."""

from ruinedfooocus.core.translation_manager import localize, request_locale, translate_ui


def quant_choices(choices, locale=None, *, static=False):
    locale = request_locale() if locale is None else locale
    captions = {
        "Local": translate_ui("Local") if static else localize("Local", locale),
        "Download": translate_ui("Download") if static else localize("Download", locale),
        "Unavailable in this view": translate_ui("Unavailable in this view")
        if static
        else localize("Unavailable in this view", locale),
    }
    result = []
    for label, value in choices:
        # Only the catalogue-owned status slot is translatable. The quantization,
        # size hint, filename and any following local directory stay literal.
        parts = label.split(" · ")
        index = 2 if len(parts) > 2 and parts[1].startswith("~") else 1
        if len(parts) > index and parts[index] in captions:
            parts[index] = str(captions[parts[index]])
        result.append((" · ".join(parts), value))
    return result
