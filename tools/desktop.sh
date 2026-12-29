#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Thalles Campagnani
#
# Starts each graphical environment, one after the other, and runs in it the tests
# of the desktop group that belong to it:
#
#   cage      Wayland compositor for one program     wayland-full
#   labwc     Wayland compositor with windows        wayland-full wayland-window
#   xorg      X server alone                         x11-full
#   openbox   X server with a window manager         x11-full x11-window
#
#   sudo tools/desktop.sh [-b BUILD_DIR] [-e "ENV..."] [-- test options]
#
# Root is needed to read the screen. Stop your desktop first. The environment
# variables are kept: WLR_RENDERER=gles2|vulkan chooses how the compositor draws.
# The exit code is 1 if any test failed.
set -u
build=$(dirname "$0")/../build
envs="cage labwc xorg openbox"
while getopts b:e:h c; do
	case $c in
	b) build=$OPTARG ;;
	e) envs=$OPTARG ;;
	*) sed -n '5,18s/^# \{0,1\}//p' "$0"; exit 4 ;;
	esac
done
shift $((OPTIND - 1))
build=$(realpath "$build") || exit 4
[ "$(id -u)" = 0 ] || { echo "$0: run it as root" >&2; exit 4; }

tmp=$(mktemp -d) || exit 4
chmod 700 "$tmp"
xpid=
cleanup() {
	[ -n "$xpid" ] && kill "$xpid" 2>/dev/null && wait "$xpid" 2>/dev/null
	xpid=
}
trap 'cleanup; rm -rf "$tmp"' EXIT

# the tests of one environment; the result lines go to a file
cat >"$tmp/run.sh" <<E
#!/bin/bash
tests=\$1; shift
"$build/testGpuFwVulkan" "\$@" \$tests >>"$tmp/out" 2>>"$tmp/err"
E
chmod +x "$tmp/run.sh"

export XDG_RUNTIME_DIR=$tmp WLR_LIBINPUT_NO_DEVICES=1 SEATD_VTBOUND=0
unset DISPLAY WAYLAND_DISPLAY

wayland() { # tests, compositor command
	local tests=$1; shift
	timeout -k 5 200 seatd-launch -- "$@" "$tmp/run.sh '$tests' $opts" >"$tmp/log" 2>&1
}

xorg() { # tests, window manager or nothing
	local tests=$1 n=; shift
	mkfifo "$tmp/fd"
	Xorg -displayfd 3 -nolisten tcp -noreset -logfile "$tmp/Xorg.log" 3>"$tmp/fd" >"$tmp/log" 2>&1 &
	xpid=$!
	read -r -t 20 n <"$tmp/fd"
	rm -f "$tmp/fd"
	[ -n "$n" ] || { cleanup; return 1; }
	export DISPLAY=:$n
	if [ $# -gt 0 ]; then
		"$@" >>"$tmp/log" 2>&1 &
		sleep 2
	fi
	eval "timeout -k 5 200 $tmp/run.sh '$tests' $opts"
	unset DISPLAY
	cleanup
}

opts=$(printf ' %q' "$@")
rc=0
for e in $envs; do
	echo "== $e"
	: >"$tmp/out"; : >"$tmp/err"; : >"$tmp/log"
	case $e in
	cage) wayland "wayland-full" cage -- sh -c ;;
	labwc) mkdir -p "$tmp/labwc"; wayland "wayland-full wayland-window" labwc -C "$tmp/labwc" -S ;;
	xorg) xorg "x11-full" ;;
	openbox) xorg "x11-full x11-window" openbox ;;
	*) echo "unknown environment $e" >&2; exit 4 ;;
	esac
	cat "$tmp/out"
	grep -E '^testGpuFwVulkan' "$tmp/err"
	if ! grep -q '^PASS' "$tmp/out"; then
		echo "nothing passed; the end of the log of $e:"
		tail -n 15 "$tmp/log"
		rc=1
	fi
	grep -qE '^(FAIL|TIMEOUT|LOST|ERROR)' "$tmp/out" && rc=1
done
exit $rc
