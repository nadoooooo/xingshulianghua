from importlib import import_module, util

from vnpy import __version__ as vnpy_version
from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine


GATEWAY_CANDIDATES = [
    ("vnpy_okx", "OkxGateway", "OKX", "已安装并可注册"),
    ("vnpy_xtp", "XtpGateway", "XTP", "A股股票/ETF网关，macOS通常需要XTP原生SDK库"),
    ("vnpy_ctp", "CtpGateway", "CTP", "期货网关，适合期货不是A股股票"),
]


def inspect_gateways() -> list[dict]:
    rows = []
    for module_name, class_name, display_name, note in GATEWAY_CANDIDATES:
        available = util.find_spec(module_name) is not None
        registered = False
        error = ""
        if available:
            try:
                module = import_module(module_name)
                gateway_class = getattr(module, class_name)
                event_engine = EventEngine()
                main_engine = MainEngine(event_engine)
                main_engine.add_gateway(gateway_class)
                registered = display_name in main_engine.get_all_gateway_names()
                main_engine.close()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        rows.append({
            "module": module_name,
            "class": class_name,
            "name": display_name,
            "installed": available,
            "registered": registered,
            "note": note,
            "error": error,
        })
    return rows


if __name__ == "__main__":
    print(f"vnpy_version={vnpy_version}")
    for row in inspect_gateways():
        status = "registered" if row["registered"] else "not_registered"
        installed = "installed" if row["installed"] else "missing"
        print(f"{row['name']} {row['module']} {installed} {status} {row['note']} {row['error']}")

