from vnpy import __version__
from vnpy.event import Event, EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.setting import SETTINGS


if __name__ == "__main__":
    event_engine = EventEngine()
    event_engine.start()
    event_engine.put(Event("deploy_test"))
    event_engine.stop()

    main_engine = MainEngine(EventEngine())
    gateway_names = main_engine.get_all_gateway_names()
    main_engine.close()

    print(f"vnpy_version={__version__}")
    print(f"database={SETTINGS.get('database.name')}")
    print(f"gateway_count={len(gateway_names)}")
    print("vnpy_deploy_smoke_test=ok")

