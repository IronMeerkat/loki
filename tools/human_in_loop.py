import logging
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def request_human_intervention(reason: str) -> str:
    """Request human intervention when encountering a CAPTCHA, verification challenge,
    login wall, cookie consent, or any other obstacle that requires a real human to resolve.

    Call this tool whenever you hit a blocker that you cannot bypass programmatically.
    Execution will pause until the human confirms they have resolved the issue.

    Args:
        reason: A clear description of what obstacle was encountered and what
                the human needs to do (e.g. "CAPTCHA on login page - please solve it").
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
