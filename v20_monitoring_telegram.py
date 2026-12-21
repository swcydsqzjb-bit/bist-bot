from __future__ import annotations
from tg_utf8_common import csv, js, n, send, t

RESULT_FILE = "v20_monitoring_plan.csv"
STATUS_FILE = "v20_monitoring_status.json"

def icon(state: str) -> str:
    return {
        "AKTİF TEYİT": "🟢",
        "TEYİT BEKLE": "🔵",
        "SADECE TAKİP": "🟡",
        "PASİF": "🔴",
    }.get(state, "⚪")

def format_level(price_value, reference_price: float) -> str:
    price = n(price_value)
    if price <= 0:
        return "—"
    if reference_price <= 0:
        return f"{price:.2f}"
    change_pct = (price / reference_price - 1) * 100
    return f"{price:.2f} ({change_pct:+.2f}%)"


def main() -> None:
    frame = csv(RESULT_FILE)
    status = js(STATUS_FILE)

    if frame.empty:
        send(
            "🧭 LARUS V20.4 İZLEME PLANI\n\n"
            "Bugün izleme planı üretilecek uygun aday bulunamadı."
        )
        return

    message = (
        "🧭 LARUS V20.4 İZLEME PLANI\n\n"
        f"Planlanan aday: {len(frame)}\n"
        f"Aktif teyit: {int(n(status.get('active_confirmation_count')))}\n"
        f"Teyit bekleyen: {int(n(status.get('waiting_confirmation_count')))}\n\n"
    )

    for _, row in frame.iterrows():
        state = t(row.get("monitoring_state"))
        reference_price = n(row.get("reference_price"), n(row.get("close")))
        rank = int(n(row.get("plan_rank"), n(row.get("monitor_rank"))))
        message += (
            f"{icon(state)} {rank}. {t(row.get('symbol'))}\n"
            f"Durum: {state}\n"
            f"Model ağırlığı: %{n(row.get('model_weight_pct')):.1f}\n"
            f"Referans fiyat: {format_level(reference_price, 0)}\n"
            f"Yeniden değerlendirme: {int(n(row.get('review_horizon_days')))} işlem günü\n"
            f"Kontrol kuralı: {t(row.get('review_rule'))}\n\n"
            "İstatistiksel takip bölgeleri:\n"
            f"• Geçersizlik bölgesi: {format_level(row.get('invalidation_price'), reference_price)}\n"
            f"• İlk gözlem bölgesi: {format_level(row.get('first_observation_price'), reference_price)}\n"
            f"• Olumlu senaryo bölgesi: {format_level(row.get('optimistic_price'), reference_price)}\n"
            f"• Risk: {t(row.get('risk_class'))} | {n(row.get('risk_score')):.1f}/100\n"
        )

        conflict = t(row.get("conflict_note"))
        if conflict:
            message += f"• Motor notu: {conflict}\n"

        message += "\n--------------------\n\n"

    message += (
        "⚠️ Fiyat bölgeleri geçmiş örneklerden türetilmiş istatistiksel "
        "izleme seviyeleridir; alım-satım talimatı veya garanti değildir."
    )
    send(message)

if __name__ == "__main__":
    main()
