#!/bin/bash
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FW_DIR="/lib/firmware/xilinx/kv260-od-dpu"

if [ "${EUID:-$(id -u)}" -ne 0 ]; then
    exec sudo "$0" "$@"
fi

if ! command -v xmutil >/dev/null 2>&1; then
    echo "ERROR: xmutil not found on system." >&2
    exit 1
fi

if [ ! -f "$PKG_DIR/kv260-od-dpu.dtbo" ] && [ -f "$PKG_DIR/kv260-od-dpu.dtsi" ]; then
    echo "[0/4] Compiling device-tree overlay kv260-od-dpu.dtbo ..."
    dtc -@ -I dts -O dtb -o "$PKG_DIR/kv260-od-dpu.dtbo" "$PKG_DIR/kv260-od-dpu.dtsi"
fi

for req in kv260-od-dpu.bit.bin kv260-od-dpu.dtbo shell.json; do
    if [ ! -f "$PKG_DIR/$req" ]; then
        echo "ERROR: Missing package file '$PKG_DIR/$req'." >&2
        exit 1
    fi
done

echo "[1/4] Installing firmware files to $FW_DIR ..."
mkdir -p "$FW_DIR"
install -m 0644 -o root -g root "$PKG_DIR/kv260-od-dpu.bit.bin" "$FW_DIR/"
install -m 0644 -o root -g root "$PKG_DIR/kv260-od-dpu.dtbo"    "$FW_DIR/"
install -m 0644 -o root -g root "$PKG_DIR/shell.json"        "$FW_DIR/"

echo "[2/4] Ensuring uio_pdrv_genirq kernel module is loaded ..."
modprobe uio_pdrv_genirq of_id=generic-uio 2>/dev/null || modprobe uio_pdrv_genirq || true

if [ -d "$PKG_DIR/driver" ]; then
    echo "[2b/4] Building & loading dpu_cma coherent CMA buffer module ..."
    make -C "$PKG_DIR/driver" clean >/dev/null 2>&1 || true
    make -C "$PKG_DIR/driver"
    rmmod dpu_cma 2>/dev/null || true
    insmod "$PKG_DIR/driver/dpu_cma.ko"
    chmod 0666 /dev/dpu_cma 2>/dev/null || true
fi

echo "[3/4] Unloading previous FPGA app (if active) and loading kv260-od-dpu ..."
xmutil unloadapp 2>/dev/null || true
xmutil loadapp kv260-od-dpu

echo "[4/4] Verification:"
xmutil listapps || true
echo "FPGA state: $(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo unknown)"
ls -la /dev/dpu_cma 2>&1 || true
for u in /sys/class/uio/uio*/name; do
    if [ -e "$u" ]; then
        uname="$(cat "$u")"
        echo "  $u -> $uname"
        if [[ "$uname" == kv260_od_dpu* ]]; then
            chmod 0666 "/dev/$(basename "$(dirname "$u")")" 2>/dev/null || true
        fi
    fi
done
dmesg | tail -n 25 | grep -iE "fpga|uio|kv260_od_dpu|dpu_cma|fclk|afi|overlay" || true
