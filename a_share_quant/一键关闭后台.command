#!/bin/zsh

set -u

PLIST_ID="com.xingshu.quant.dashboard"
USER_ID="$(id -u)"

launchctl disable "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true
launchctl bootout "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true
echo "星枢量化后台已关闭；再次运行“一键启动控制台.command”即可恢复常驻服务。"
