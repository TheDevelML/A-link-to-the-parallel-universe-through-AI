"""
AI Commentator v3.0
main.py

Purpose:
    Wire the v3.0 pipeline together and run the live commentator loop.

What this file does:
    - Load config/default.yaml
    - Create logger
    - Create event bus and runtime state
    - Load profiles and active character
    - Create capture, STT, perception, LLM, and TTS modules
    - Subscribe modules to the event bus
    - Run startup health checks
    - Start live services
    - Keep the process alive until Ctrl+C

Design principle:
    main.py should orchestrate modules, not contain pipeline logic. If behavior
    gets complicated, it belongs in the module that owns that responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import signal
import sys
import time

from character.manager import CharacterManager, character_manager_from_config
from core.config_loader import ConfigError, RuntimeConfig, describe_config, load_config
from core.event_bus import EventBus
from core.events import system_started, system_warning
from core.runtime_state import RuntimeState, runtime_state_from_config
from decision.decision_engine import DecisionEngine, decision_engine_from_config
from diagnostics.logger import PipelineLogger, logger_from_config
from input.screen_capture import ScreenCapture, screen_capture_from_config
from input.stt_base import BaseSTTEngine, MockSTTEngine, stt_settings_from_config
from input.vosk_stt import VoskSTTEngine, vosk_stt_from_config
from intent.intent_engine import IntentEngine, intent_engine_from_config
from llm.llm_client import LLMClient, llm_client_from_config
from llm.reply_engine import ReplyEngine, reply_engine_from_config
from output.alltalk_tts import AllTalkTTSEngine, alltalk_tts_from_config
from output.tts_base import MockTTSEngine, TTSEngineSettings
from output.tts_manager import TTSManager, tts_manager_from_config
from output.windows_tts import WindowsTTSEngine, windows_tts_from_config
from perception.perception_manager import PerceptionManager, perception_manager_from_config
from perception.vlm_client import VLMClient, vlm_client_from_config
from profiles.manager import ProfileManager, profile_manager_from_config
from services.health_check import HealthChecker, health_checker_from_config


@dataclass
class PipelineServices:
    """Container for all live pipeline services."""

    config: RuntimeConfig
    logger: PipelineLogger
    event_bus: EventBus
    runtime_state: RuntimeState
    profile_manager: ProfileManager
    character_manager: CharacterManager
    screen_capture: ScreenCapture
    stt_engine: BaseSTTEngine
    vlm_client: VLMClient
    perception_manager: PerceptionManager
    intent_engine: IntentEngine
    decision_engine: DecisionEngine
    llm_client: LLMClient
    reply_engine: ReplyEngine
    fast_tts: WindowsTTSEngine | MockTTSEngine
    quality_tts: Optional[AllTalkTTSEngine]
    tts_manager: TTSManager
    health_checker: HealthChecker


class PipelineApp:
    """Top-level live pipeline application."""

    def __init__(self, config_path: str = "config/default.yaml", use_mock_stt: bool = False, use_mock_tts: bool = False) -> None:
        self.config_path = config_path
        self.use_mock_stt = use_mock_stt
        self.use_mock_tts = use_mock_tts
        self.services: Optional[PipelineServices] = None
        self._stop_requested = False

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def build(self) -> PipelineServices:
        """Build all pipeline services but do not start live capture/STT yet."""

        config = load_config(self.config_path)
        logger = logger_from_config(config)
        logger.info("STARTUP", "Config loaded", summary=describe_config(config))

        event_bus = EventBus(logger=logger)
        runtime_state = runtime_state_from_config(config)

        profile_manager = profile_manager_from_config(config, logger=logger, event_bus=event_bus)
        character_manager = character_manager_from_config(config, logger=logger, event_bus=event_bus)

        screen_capture = screen_capture_from_config(config, event_bus=event_bus, logger=logger)

        vlm_client = vlm_client_from_config(config, logger=logger)
        perception_manager = perception_manager_from_config(
            config,
            vlm_client=vlm_client,
            screen_capture=screen_capture,
            runtime_state=runtime_state,
            profile_manager=profile_manager,
            event_bus=event_bus,
            logger=logger,
        )

        intent_engine = intent_engine_from_config(
            config,
            profile_manager=profile_manager,
            runtime_state=runtime_state,
            event_bus=event_bus,
            logger=logger,
        )

        decision_engine = decision_engine_from_config(
            config,
            runtime_state=runtime_state,
            profile_manager=profile_manager,
            event_bus=event_bus,
            logger=logger,
        )

        llm_client = llm_client_from_config(config, logger=logger)
        reply_engine = reply_engine_from_config(
            config,
            llm_client=llm_client,
            runtime_state=runtime_state,
            profile_manager=profile_manager,
            character_manager=character_manager,
            event_bus=event_bus,
            logger=logger,
        )

        if self.use_mock_tts:
            fast_tts: WindowsTTSEngine | MockTTSEngine = MockTTSEngine(
                TTSEngineSettings(enabled=True, mode="fast", provider="mock"),
                logger=logger,
            )
            quality_tts = None
            logger.warning("STARTUP", "Using mock TTS engine")
        else:
            fast_tts = windows_tts_from_config(config, logger=logger)
            quality_tts = alltalk_tts_from_config(config, logger=logger)

        tts_manager = tts_manager_from_config(
            config,
            fast_engine=fast_tts,
            quality_engine=quality_tts,
            runtime_state=runtime_state,
            event_bus=event_bus,
            logger=logger,
        )

        if self.use_mock_stt:
            stt_engine: BaseSTTEngine = MockSTTEngine(
                stt_settings_from_config(config),
                event_bus=event_bus,
                logger=logger,
                profile_manager=profile_manager,
                runtime_state=runtime_state,
            )
            logger.warning("STARTUP", "Using mock STT engine")
        else:
            stt_engine = vosk_stt_from_config(
                config,
                event_bus=event_bus,
                logger=logger,
                profile_manager=profile_manager,
                runtime_state=runtime_state,
            )

        health_checker = health_checker_from_config(config, logger=logger)

        services = PipelineServices(
            config=config,
            logger=logger,
            event_bus=event_bus,
            runtime_state=runtime_state,
            profile_manager=profile_manager,
            character_manager=character_manager,
            screen_capture=screen_capture,
            stt_engine=stt_engine,
            vlm_client=vlm_client,
            perception_manager=perception_manager,
            intent_engine=intent_engine,
            decision_engine=decision_engine,
            llm_client=llm_client,
            reply_engine=reply_engine,
            fast_tts=fast_tts,
            quality_tts=quality_tts,
            tts_manager=tts_manager,
            health_checker=health_checker,
        )

        self.services = services
        self._subscribe_services(services)
        return services

    def _subscribe_services(self, services: PipelineServices) -> None:
        """Connect event-driven modules to the event bus."""

        bus = services.event_bus

        services.runtime_state.subscribe_to_bus(bus)
        services.profile_manager.subscribe_to_bus(bus, runtime_state=services.runtime_state)
        services.character_manager.subscribe_to_bus(bus)
        services.perception_manager.subscribe_to_bus(bus)
        services.intent_engine.subscribe_to_bus(bus)
        services.decision_engine.subscribe_to_bus(bus)
        services.reply_engine.subscribe_to_bus(bus)
        services.tts_manager.subscribe_to_bus(bus)

        services.logger.info(
            "STARTUP",
            "Services subscribed to event bus",
            subscription_count=bus.subscription_count(),
        )

    def run_health_check(self, services: PipelineServices, block_on_required_failures: bool = True) -> None:
        """Run health checks and optionally abort on required failures."""

        report = services.health_checker.run_all(
            vlm_client=services.vlm_client,
            llm_client=services.llm_client,
            alltalk_engine=services.quality_tts,
            character_manager=services.character_manager,
            profile_manager=services.profile_manager,
        )

        print("\n" + report.human_summary() + "\n")

        if not report.ok_to_start and block_on_required_failures:
            failure_names = ", ".join(result.name for result in report.required_failures)
            raise RuntimeError(f"Startup health check blocked launch. Required failure(s): {failure_names}")

    def start(self) -> None:
        """Start the live pipeline."""

        services = self.services or self.build()
        self._install_signal_handlers()

        services.event_bus.start()
        services.event_bus.publish(
            system_started(
                source="main",
                active_profile=services.profile_manager.active_profile().name,
                active_character=services.character_manager.active_name,
            )
        )

        services.tts_manager.start()
        services.screen_capture.start()
        services.stt_engine.start()

        services.logger.info("STARTUP", "AI Commentator v3.0 is live")

    # ------------------------------------------------------------------
    # Main loop and shutdown
    # ------------------------------------------------------------------

    def run_forever(self) -> None:
        """Run until Ctrl+C or stop request."""

        services = self.services
        if services is None:
            raise RuntimeError("Pipeline services are not built. Call build() or start() first.")

        services.logger.info("MAIN", "Entering main loop. Press Ctrl+C to stop.")

        try:
            while not self._stop_requested:
                time.sleep(0.5)
        except KeyboardInterrupt:
            services.logger.info("MAIN", "Keyboard interrupt received")
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop live services in safe order."""

        if self._stop_requested:
            return
        self._stop_requested = True

        services = self.services
        if services is None:
            return

        logger = services.logger
        logger.info("SHUTDOWN", "Stopping AI Commentator v3.0")

        try:
            services.event_bus.publish(system_warning("pipeline_shutdown_requested", source="main"))
        except Exception:
            pass

        # Stop input first so no new work enters the pipeline.
        safe_call(logger, "stt_engine.stop", lambda: services.stt_engine.stop(timeout=3.0))
        safe_call(logger, "screen_capture.stop", lambda: services.screen_capture.stop(timeout=3.0))

        # Stop output next so speech is interrupted/cleaned up.
        safe_call(logger, "tts_manager.stop", lambda: services.tts_manager.stop(timeout=3.0, interrupt=True))

        # Let event bus drain very briefly, then stop.
        safe_call(logger, "event_bus.stop", lambda: services.event_bus.stop(timeout=3.0, drain=True))

        logger.info(
            "SHUTDOWN",
            "Pipeline stopped",
            event_bus=services.event_bus.stats(),
            runtime_state=services.runtime_state.snapshot(),
            screen_capture=services.screen_capture.stats(),
            stt=services.stt_engine.stats(),
            perception=services.perception_manager.stats(),
            decision=services.decision_engine.stats(),
            reply=services.reply_engine.stats(),
            tts=services.tts_manager.stats(),
        )
        logger.close()

    def _install_signal_handlers(self) -> None:
        def _handler(_signum, _frame) -> None:
            self._stop_requested = True

        try:
            signal.signal(signal.SIGINT, _handler)
            signal.signal(signal.SIGTERM, _handler)
        except Exception:
            # Some environments do not allow signal handler changes.
            pass


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def safe_call(logger: PipelineLogger, name: str, func) -> None:
    try:
        func()
    except Exception as error:  # noqa: BLE001
        logger.exception("SHUTDOWN", f"Safe call failed: {name}", error)


def parse_args(argv: list[str]) -> dict[str, object]:
    """Small dependency-free CLI parser."""

    args: dict[str, object] = {
        "config": "config/default.yaml",
        "skip_health_block": False,
        "mock_stt": False,
        "mock_tts": False,
        "health_only": False,
    }

    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("--config", "-c") and index + 1 < len(argv):
            args["config"] = argv[index + 1]
            index += 2
            continue
        if arg == "--skip-health-block":
            args["skip_health_block"] = True
        elif arg == "--mock-stt":
            args["mock_stt"] = True
        elif arg == "--mock-tts":
            args["mock_tts"] = True
        elif arg == "--health-only":
            args["health_only"] = True
        elif arg in ("--help", "-h"):
            print_help()
            raise SystemExit(0)
        else:
            print(f"Unknown argument: {arg}")
            print_help()
            raise SystemExit(2)
        index += 1

    return args


def print_help() -> None:
    print(
        """
AI Commentator v3.0

Usage:
  python main.py [options]

Options:
  --config, -c PATH       Path to config file. Default: config/default.yaml
  --health-only           Build services, run health check, then exit.
  --skip-health-block     Do not abort when required health checks fail.
  --mock-stt              Use mock STT instead of Vosk microphone listener.
  --mock-tts              Use mock TTS instead of Windows/AllTalk TTS.
  --help, -h              Show this help.
""".strip()
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)

    app: Optional[PipelineApp] = None

    try:
        app = PipelineApp(
            config_path=str(args["config"]),
            use_mock_stt=bool(args["mock_stt"]),
            use_mock_tts=bool(args["mock_tts"]),
        )
        services = app.build()
        app.run_health_check(
            services,
            block_on_required_failures=not bool(args["skip_health_block"]),
        )

        if bool(args["health_only"]):
            services.logger.info("MAIN", "Health-only mode complete")
            services.logger.close()
            return 0

        app.start()
        app.run_forever()
        return 0

    except ConfigError as error:
        print(f"[CONFIG ERROR] {error}")
        return 1
    except Exception as error:  # noqa: BLE001
        if app is not None and app.services is not None:
            app.services.logger.exception("MAIN", "Fatal startup/runtime error", error)
            app.stop()
        else:
            print(f"[FATAL] {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
