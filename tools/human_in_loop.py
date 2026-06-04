import logging
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def request_human_intervention(reason: str) -> str:
    """Pause for a real human when browser tools cannot clear the blocker.

    Use ONLY for: CAPTCHA, 2FA/MFA, hardware security keys, visual puzzles, bot checks,
    cookie/consent gates that block automation, or access still denied after you already
    tried programmatic login with supplied credentials (snapshot → fill → submit).

    Do NOT use for ordinary username/password login when credentials were provided —
    use take_snapshot, fill_by_uid, fill_form_by_uid, and click_by_uid first.

    Execution pauses until the human confirms the issue is resolved.

    Args:
        reason: What blocked you and what the human must do
                (e.g. "CAPTCHA on login — please solve it").
    """
    logger.info(f"🛑 Human intervention requested: {reason}")

    print("\n" + "=" * 60)
    print("🚨 HUMAN INTERVENTION REQUIRED 🚨")
    print("=" * 60)
    print(f"\n📋 Reason: {reason}")
    print("\nPlease resolve the issue, then press Enter to continue...")
    print("=" * 60 + "\n")

    input("⏸️  Waiting for human... [Press Enter when done] ")

    logger.info("✅ Human confirmed — resuming execution")
    return "Human has resolved the issue. You may continue."
