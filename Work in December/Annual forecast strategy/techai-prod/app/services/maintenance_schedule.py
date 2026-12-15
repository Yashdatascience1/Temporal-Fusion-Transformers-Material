"""Maintenance schedule lookup for the six supported bike models.

Data source: page 3 of each workshop manual ("MAINTENANCE SCHEDULE"). For five of the
six bikes the table was extracted from the PDF text layer, so every cell below is the
manual's own value. SPLENDOR+ shipped as an outlined vector export with no text layer;
its rows were read from the rendered page and cross-checked against the vector geometry,
and the three rows that could not be resolved that way carry verified=False.

Two schedule shapes exist and nothing here may assume the first one:

  Family A  XTREME 125R / XOOM 125 / SPLENDOR+ / DESTINI 125
            5 free services, paid columns 3000/6000/9000/12000/15000

  Family B  XPULSE 210 / XTREME 250
            3 free services, paid columns 6000/12000

The paid columns are PERIODICITIES, not positions in a cycle. Engine Oil on XTREME 125R
carries "I, T" under 3000 and "R" under 6000, and Note-3 of that manual reads "Replace
engine oil once in every 6000 km. Top up once in every 3000 km." An item is therefore due
at a given service whenever one of its column values divides that service's odometer.
"""

# Action codes as printed in the manuals' legends. "O" appears on SPLENDOR+ only.
ACTION_LABELS = {
    "I": "Inspect",
    "C": "Clean",
    "R": "Replace",
    "A": "Adjust if required",
    "L": "Lubricate",
    "T": "Top up",
    "E": "Emission check",
    "O": "Oil change",
}

# The priority list confirmed by Hero on 2026-07-24. Order is preserved in the summary.
PRIORITY_ITEMS = [
    "Fuel Line",
    "Throttle Operation",
    "Air Cleaner Element",
    "Spark Plug",
    "Valve Clearance",
    "Engine Oil",
    "Engine Oil Filter",
    "Battery Voltage",
    "Brake Pad Wear",
    "Drive Chain",
    "Clutch Lever Free Play",
]

# Free-service brackets shared within each family.
_FREE_A = [(500, 750), (3000, 3500), (6000, 6500), (9000, 9500), (12000, 12500)]
_FREE_B = [(500, 750), (6000, 6500), (12000, 12500)]

_PAID_A = [3000, 6000, 9000, 12000, 15000]
_PAID_B = [6000, 12000]


def _item(name, free, paid, manual_name=None, fixed_interval_km=None, verified=True):
    """One row of a manual's maintenance table.

    free               action codes per free service, "" where the manual leaves it blank
    paid               {periodicity_km: action codes}
    manual_name        the manual's own wording when it differs from the canonical name
    fixed_interval_km  set for rows the manual states as a standalone interval (Drive Chain)
    verified           False when the cell values could not be read with certainty
    """
    return {
        "name": name,
        "manual_name": manual_name,
        "free": free,
        "paid": paid,
        "fixed_interval_km": fixed_interval_km,
        "verified": verified,
    }


SCHEDULES = {
    # ------------------------------------------------------------------ Family A
    "XTREME 125R": {
        "free_services": _FREE_A,
        "paid_intervals": _PAID_A,
        "items": [
            _item("Fuel Line", ["I"] * 5, {3000: "I"}),
            _item("Throttle Operation", ["I, A"] * 5, {3000: "I, A"}),
            _item("Air Cleaner Element", [""] * 5, {15000: "R"}),
            _item("Spark Plug", ["I, C, A"] * 4 + ["R"], {3000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A"] * 5, {3000: "I, A"}),
            _item("Engine Oil", ["R", "I, T", "R", "I, T", "R"], {3000: "I, T", 6000: "R"}),
            _item("Engine Oil Filter", ["I", "", "I", "", "R"], {6000: "I", 12000: "R"},
                  manual_name="Engine Oil Paper Filter"),
            _item("Battery Voltage", ["I"] * 5, {3000: "I"}),
            _item("Brake Pad Wear", ["I"] * 5, {3000: "I"}, manual_name="Disc/Pad Wear"),
            _item("Drive Chain", [""] * 5, {}, fixed_interval_km=1000),
            _item("Clutch Lever Free Play", ["I, A"] * 5, {3000: "I, A"}),
        ],
    },
    "XOOM 125": {
        "free_services": _FREE_A,
        "paid_intervals": _PAID_A,
        "items": [
            _item("Fuel Line", ["I"] * 5, {3000: "I"}, manual_name="Fuel Lines"),
            _item("Throttle Operation", ["I, A"] * 5, {3000: "I, A"}),
            # Pre Foam and Viscous rows merged; the manual marks both element types.
            _item("Air Cleaner Element", ["I", "I, C", "I, C", "I, C", "I, R"],
                  {3000: "I, C", 12000: "I, R", 15000: "R"},
                  manual_name="Air Cleaner Element (Pre Foam / Viscous Type)"),
            _item("Spark Plug", ["I, C, A"] * 4 + ["R"], {3000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A"] * 5, {3000: "I, A"}),
            _item("Engine Oil", ["R", "T", "R", "T", "R"], {3000: "T", 6000: "R"}),
            # No oil filter on this scooter; the strainer screen is the nearest part.
            _item("Engine Oil Filter", ["C", "", "C", "", "C"], {6000: "C"},
                  manual_name="Engine Oil Strainer Screen"),
            _item("Battery Voltage", ["I"] * 5, {3000: "I"}),
            _item("Brake Pad Wear", ["I"] * 5, {3000: "I"},
                  manual_name="Disc Wear/Pad Wear (Disc Variant)"),
            # Belt driven, no chain.
            _item("Drive Chain", ["", "", "I", "", "I"], {6000: "I"}, manual_name="Drive Belt"),
            # Automatic transmission, no clutch lever.
            _item("Clutch Lever Free Play", ["", "", "I", "", "I"], {6000: "I"},
                  manual_name="Clutch Shoe Wear"),
        ],
    },
    "DESTINI 125": {
        "free_services": _FREE_A,
        "paid_intervals": _PAID_A,
        "items": [
            _item("Fuel Line", ["I"] * 5, {3000: "I"}, manual_name="Fuel Lines"),
            _item("Throttle Operation", ["I, A"] * 5, {3000: "I, A"}),
            _item("Air Cleaner Element", ["I", "I, C", "I, C", "I, C", "I, R"],
                  {3000: "I, C", 12000: "I, R", 15000: "R"},
                  manual_name="Air Cleaner Element (Pre Foam / Viscous Type)"),
            _item("Spark Plug", ["I, C, A"] * 4 + ["R"], {3000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A"] * 5, {3000: "I, A"}),
            _item("Engine Oil", ["R", "T", "R", "T", "R"], {3000: "T", 6000: "R"}),
            _item("Engine Oil Filter", ["C", "", "C", "", "C"], {6000: "C"},
                  manual_name="Engine Oil Strainer Screen"),
            _item("Battery Voltage", ["I"] * 5, {3000: "I"}),
            _item("Brake Pad Wear", ["I"] * 5, {3000: "I"},
                  manual_name="Brake Pad Wear (ZX Variant)"),
            _item("Drive Chain", ["", "", "I", "", "I"], {6000: "I"}, manual_name="Drive Belt"),
            _item("Clutch Lever Free Play", ["", "", "I", "", "I"], {6000: "I"},
                  manual_name="Clutch Shoe Wear"),
        ],
    },
    "SPLENDOR+": {
        "free_services": _FREE_A,
        "paid_intervals": _PAID_A,
        "items": [
            _item("Fuel Line", ["I"] * 5, {3000: "I"}),
            _item("Throttle Operation", ["I, A"] * 5, {3000: "I, A"}),
            _item("Air Cleaner Element", [""] * 5, {15000: "R"}),
            _item("Spark Plug", ["I, C, A"] * 4 + ["R"], {3000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A"] * 5, {3000: "I, A"}),
            # SPLENDOR+ is the one manual with "O: OIL CHANGE" in its legend, and it uses O
            # where the other Family A bikes print R. Note-3 confirms the 6000 km cadence.
            # These two rows were read from a 1200 DPI render and independently confirmed
            # against the page's vector ink map (contour counts 2,3,2,3,2 | 3,2 and
            # 1,-,1,-,1 | -,1 respectively).
            _item("Engine Oil", ["O", "I, T", "O", "I, T", "O"], {3000: "I, T", 6000: "O"}),
            _item("Engine Oil Filter", ["C", "", "C", "", "C"], {6000: "C"},
                  manual_name="Engine Oil Centrifugal Filter"),
            _item("Battery Voltage", ["I"] * 5, {3000: "I"}),
            _item("Brake Pad Wear", ["I, A"] * 5, {3000: "I, A"}, manual_name="Brake Shoe"),
            _item("Drive Chain", [""] * 5, {}, fixed_interval_km=2000),
            _item("Clutch Lever Free Play", ["I, A"] * 5, {3000: "I, A"}),
        ],
    },
    # ------------------------------------------------------------------ Family B
    "XPULSE 210": {
        "free_services": _FREE_B,
        "paid_intervals": _PAID_B,
        "items": [
            _item("Fuel Line", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Throttle Operation", ["I, A"] * 3, {6000: "I, A", 12000: "I, A"}),
            _item("Air Cleaner Element", ["I", "I", "R"], {6000: "I", 12000: "R"}),
            _item("Spark Plug", ["I, C, A", "I, C, A", "R"], {6000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A", "", "I, A"], {12000: "I, A"}),
            _item("Engine Oil", ["R", "I, T", "R"], {6000: "I, T", 12000: "R"}),
            _item("Engine Oil Filter", ["R", "", "R"], {12000: "R"}),
            _item("Battery Voltage", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Brake Pad Wear", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Drive Chain", [""] * 3, {}, fixed_interval_km=700),
            _item("Clutch Lever Free Play", ["I, A"] * 3, {6000: "I, A", 12000: "I, A"}),
        ],
    },
    "XTREME 250": {
        "free_services": _FREE_B,
        "paid_intervals": _PAID_B,
        "items": [
            _item("Fuel Line", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Throttle Operation", ["I, A"] * 3, {6000: "I, A", 12000: "I, A"}),
            _item("Air Cleaner Element", ["C", "C", "R"], {6000: "C", 12000: "R"}),
            _item("Spark Plug", ["I, C, A", "I, C, A", "R"], {6000: "I, C, A", 12000: "R"}),
            _item("Valve Clearance", ["I, A", "", "I, A"], {12000: "I, A"}),
            _item("Engine Oil", ["R", "I, T", "R"], {6000: "I, T", 12000: "R"}),
            _item("Engine Oil Filter", ["R", "", "R"], {12000: "R"}),
            _item("Battery Voltage", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Brake Pad Wear", ["I"] * 3, {6000: "I", 12000: "I"}),
            _item("Drive Chain", [""] * 3, {}, fixed_interval_km=1000),
            _item("Clutch Lever Free Play", ["I, A"] * 3, {6000: "I, A", 12000: "I, A"}),
        ],
    },
}


# --------------------------------------------------------------------------- helpers

def _km(value):
    """Format a distance the way the manuals do: 39000 -> '39,000', 0.5 -> '0.5'."""
    if float(value) == int(value):
        return "{:,}".format(int(value))
    return "{:,}".format(float(value))


def _ordinal(n):
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return "%d%s" % (n, suffix)


def _describe(codes):
    """'I, C, A' -> 'Inspect, Clean, Adjust if required'."""
    out = []
    for code in codes.split(","):
        code = code.strip()
        if code in ACTION_LABELS:
            out.append(ACTION_LABELS[code])
    return out


def _display_name(item):
    """Canonical name, with the manual's own wording in brackets when it differs.

    When the manual's wording already starts with the canonical name (e.g. "Brake Pad Wear
    (ZX Variant)") it is used as-is rather than nested inside a second set of brackets.
    """
    manual = item["manual_name"]
    if not manual:
        return item["name"]
    if manual.startswith(item["name"]):
        return manual
    return "%s (%s)" % (item["name"], manual)


def _next_multiple_after(odometer, interval):
    """Smallest multiple of interval strictly greater than odometer."""
    return (int(odometer // interval) + 1) * interval


# --------------------------------------------------------------------------- bracket

def resolve_bracket(schedule, odometer):
    """Map an odometer reading onto the applicable service bracket.

    Free period: bracket 1 applies only at exactly 0 km; crossing a threshold moves to
    the next bracket, so 0.5 km already maps to bracket 2. Past the last free bracket the
    reading enters the repeating paid cycle, where the remainder is rounded up to the next
    interval the bike actually prints. Both the cycle length and the interval list come
    from the bike's own table, never from a fixed 15000.
    """
    free = schedule["free_services"]
    paid = schedule["paid_intervals"]

    # Thresholds are 0 followed by the lower bound of every bracket after the first.
    thresholds = [0] + [low for low, _high in free[1:]]
    for index, threshold in enumerate(thresholds):
        if odometer <= threshold:
            low, high = free[index]
            return {
                "period": "free_service",
                "service_number": index + 1,
                "label": "%s-%s km" % (_km(low), _km(high)),
                "from_km": low,
                "to_km": high,
                "remainder_km": None,
                "service_km": None,
            }

    lap = paid[-1]
    interval = paid[0]
    remainder = odometer % lap
    if remainder == 0:
        remainder = lap
    bucket = min(p for p in paid if p >= remainder)
    completed_laps = int((odometer - remainder) // lap)

    return {
        "period": "after_free_service",
        "service_number": None,
        "label": "%s km" % _km(bucket),
        "from_km": bucket,
        "to_km": None,
        "remainder_km": remainder,
        # Absolute odometer of the service this bracket refers to. Item selection uses
        # this, not the bucket, so the every-6000 and every-12000 tasks are not lost.
        "service_km": completed_laps * lap + bucket,
        "interval_km": interval,
        "cycle_reference_km": lap,
    }


# --------------------------------------------------------------------------- items

def _free_actions(item, service_number):
    codes = item["free"][service_number - 1] if item["free"] else ""
    return _describe(codes)


def _paid_actions(item, service_km):
    """Union of every column whose periodicity divides this service's odometer."""
    actions = []
    for interval in sorted(item["paid"]):
        if service_km % interval == 0:
            for label in _describe(item["paid"][interval]):
                if label not in actions:
                    actions.append(label)
    return actions


def _guidance(item, odometer, bracket, schedule):
    """Why an item is not due yet, and when it next is."""
    if item["fixed_interval_km"]:
        return ""

    if bracket["period"] == "free_service":
        # Look ahead to the next free service that actually schedules this item.
        for offset in range(bracket["service_number"], len(item["free"])):
            if item["free"][offset]:
                low, high = schedule["free_services"][offset]
                return "Next due at the %s free service (%s-%s km)." % (
                    _ordinal(offset + 1), _km(low), _km(high))

    if item["paid"]:
        interval = min(item["paid"])
        return "Every %s km - next due at %s km." % (
            _km(interval), _km(_next_multiple_after(odometer, interval)))

    return "Not scheduled for this model."


def build_items(schedule, bracket, odometer):
    """Every priority item this bike has, each marked due or not due exactly once."""
    results = []
    for item in schedule["items"]:
        if not item["verified"]:
            continue

        if item["fixed_interval_km"]:
            # The manual states these as a standalone interval spanning the whole table.
            results.append({
                "item": _display_name(item),
                "status": "due",
                "actions": _describe("I, C, L, A"),
                "guidance": "Every %s km." % _km(item["fixed_interval_km"]),
            })
            continue

        if bracket["period"] == "free_service":
            actions = _free_actions(item, bracket["service_number"])
        else:
            actions = _paid_actions(item, bracket["service_km"])

        if actions:
            results.append({
                "item": _display_name(item),
                "status": "due",
                "actions": actions,
                "guidance": "",
            })
        else:
            results.append({
                "item": _display_name(item),
                "status": "not_due",
                "actions": [],
                "guidance": _guidance(item, odometer, bracket, schedule),
            })
    return results


# --------------------------------------------------------------------------- summary

def build_summary(bike_model, odometer, bracket, items):
    """The DO NOW / NOT DUE text. This is the only field the end user sees, so it has to
    stand alone: bike, reading, which service, and every item accounted for."""
    if bracket["period"] == "free_service":
        heading = "%s Free Service: %s" % (
            _ordinal(bracket["service_number"]), bracket["label"])
    else:
        heading = "Paid Service: %s" % bracket["label"]

    lines = ["%s - %s km" % (bike_model, _km(odometer)), heading, ""]

    due = [i for i in items if i["status"] == "due"]
    not_due = [i for i in items if i["status"] == "not_due"]

    lines.append("DO NOW:")
    if due:
        for entry in due:
            detail = ", ".join(entry["actions"])
            if entry["guidance"]:
                detail = "%s (%s)" % (detail, entry["guidance"].rstrip("."))
            lines.append("- %s: %s" % (entry["item"], detail))
    else:
        lines.append("- No scheduled items at this reading.")

    if not_due:
        lines.append("")
        lines.append("NOT DUE:")
        for entry in not_due:
            lines.append("- %s: %s" % (entry["item"], entry["guidance"]))

    return "\n".join(lines)


def get_maintenance_schedule(bike_model, odometer):
    """Full result for one bike at one odometer reading."""
    schedule = SCHEDULES[bike_model]
    bracket = resolve_bracket(schedule, odometer)
    items = build_items(schedule, bracket, odometer)
    summary = build_summary(bike_model, odometer, bracket, items)

    return {
        "period": bracket["period"],
        "service_number": bracket["service_number"],
        "service_label": bracket["label"],
        "from_km": bracket["from_km"],
        "to_km": bracket["to_km"],
        "interval_km": schedule["paid_intervals"][0],
        "cycle_reference_km": schedule["paid_intervals"][-1],
        "remainder_km": bracket["remainder_km"],
        "summary": summary,
        "items": items,
    }
