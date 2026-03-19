"""Script to generate XML files for MPF loop (random walk)"""

import random
import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt

def build_lv_sequence_xml_random(
    gas_min,
    gas_max,
    gas_step,
    liq_min,
    liq_max,
    liq_step,
    wlr_water_min,
    wlr_water_max,
    wlr_water_step,
    wait_init=5.0,
    wait_measurements=5.0,
    n2_pressure_percent=100.0,
    n_steps=50,
    version="17.0.1f4",
):
    """
    Random-walk style sequence:
      - Start from midpoints of gas, liquid, water (%); diesel fixed at 100%.
      - At each step, randomly choose ONE of {gas, liquid, water} to change
        by ± step size.
      - Direction is biased toward the midpoint (60% toward mean, 40% away).
      - Values are kept in [min, max]; if a step would go out of bounds,
        flip it to the other direction.
      - After each change, add Wait [s] with wait_measurements.

    Init and cleanup are identical in structure to your current build_lv_sequence_xml.
    """

    if wlr_water_step <= 0:
        raise ValueError("wlr_water_step must be > 0")

    NS = "http://www.ni.com/LVData"
    ET.register_namespace("", NS)
    lvdata = ET.Element(f"{{{NS}}}LVData")

    version_el = ET.SubElement(lvdata, "Version")
    version_el.text = version

    array = ET.SubElement(lvdata, "Array")
    name = ET.SubElement(array, "Name")
    name.text = "Array"
    dimsize = ET.SubElement(array, "Dimsize")
    dimsize.text = "0"

    step_counter = 0
    time_s = 0.0
    time_list = []
    gas_list = []
    liq_list = []
    water_list_t = []
    diesel_list_t = []

    current_gas = None
    current_liq = None
    current_water = None
    current_diesel = 100.0  # keep at 100%

    def record_state():
        """
        Helper function that adds current flow state to lists.
        """
                
        time_list.append(time_s)
        gas_list.append(current_gas)
        liq_list.append(current_liq)
        water_list_t.append(current_water)
        diesel_list_t.append(current_diesel)

    def add_cluster(action_text, parameter_value):
        """
        Helper function that adds a command under the name 'action_text' with
        the value 'parameter_value'

        Args:
            action_test: Name of action text
            parameter_value: Value of corresponding command
        """
                
        nonlocal step_counter, time_s, current_gas, current_liq, current_water, current_diesel
        step_counter += 1

        cl = ET.SubElement(array, "Cluster")

        cl_name = ET.SubElement(cl, "Name")
        cl_name.text = ""

        num_elts = ET.SubElement(cl, "NumElts")
        num_elts.text = "3"

        s = ET.SubElement(cl, "String")
        s_name = ET.SubElement(s, "Name")
        s_name.text = "Action"
        s_val = ET.SubElement(s, "Val")
        s_val.text = action_text

        d = ET.SubElement(cl, "DBL")
        d_name = ET.SubElement(d, "Name")
        d_name.text = "Parameter"
        d_val = ET.SubElement(d, "Val")
        d_val.text = f"{float(parameter_value):.14f}"

        u = ET.SubElement(cl, "U16")
        u_name = ET.SubElement(u, "Name")
        u_name.text = "Step"
        u_val = ET.SubElement(u, "Val")
        u_val.text = str(step_counter)

        # update state/time
        if action_text == "Wait [s]":
            time_s += float(parameter_value)
        elif action_text.startswith("N2 Volume:Regulation"):
            current_gas = float(parameter_value)
        elif action_text.startswith("Liquide valve:Regulation"):
            current_liq = float(parameter_value)
        elif action_text.startswith("Liquide valve:Manual"):
            current_liq = float(parameter_value)
        elif action_text.startswith("WLR:Manual Water"):
            current_water = float(parameter_value)
        elif action_text.startswith("WLR:Manual Diesel"):
            current_diesel = float(parameter_value)

        record_state()

    # ---- Initial sequence ----
    gas_mid = 0.5 * (gas_min + gas_max)
    liq_mid = 0.5 * (liq_min + liq_max)
    water_mid = 0.5 * (wlr_water_min + wlr_water_max)
    
    add_cluster("Wait [s]", wait_init)
    add_cluster("WLR:Manual Water [%]", 20.0)
    add_cluster("WLR:Manual Diesel [%]", 100.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Pump:Release", 1.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Liquide valve:Regulation [m³/h]", liq_mid)
    add_cluster("Wait [s]", 5 * wait_init)
    add_cluster("N2 Pressure:Manual [%]", n2_pressure_percent)
    add_cluster("Wait [s]", wait_init)
    add_cluster("N2 Volume:Regulation DN40 [m³/h]", 0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("N2 Volume:Regulation DN40 [m³/h]", gas_mid)
    add_cluster("Wait [s]", 10 * wait_init)
    # set initial water and diesel
    add_cluster("WLR:Manual Water [%]", water_mid)
    add_cluster("WLR:Manual Diesel [%]", current_diesel)
    add_cluster("Wait [s]", wait_measurements)

    # ensure starting internal state is set
    current_gas = gas_mid
    current_liq = liq_mid
    current_water = water_mid

    # ---------- Helper for one biased random step ----------
    def biased_step(current, vmin, vmax, step_size):
        mean = 0.5 * (vmin + vmax)
        if current is None:
            current_val = mean
        else:
            current_val = current

        # choose direction: 60% toward mean, 40% away
        toward_mean = random.random() < 0.6
        if toward_mean:
            direction = 1 if mean > current_val else -1
        else:
            direction = -1 if mean > current_val else 1

        new_val = current_val + direction * step_size

        # enforce bounds: if out of range, flip direction
        if new_val < vmin or new_val > vmax:
            new_val = current_val - direction * step_size

        # clamp just in case
        new_val = max(vmin, min(vmax, new_val))
        return new_val

    # ---------- Random-walk steps ----------
    for _ in range(n_steps):
        # randomly pick which variable to change. Add 'gas' and 'liquid' 
        # a second time for bias
        var = random.choice(["gas", "gas", "liquid", "liquid", "water"])

        if var == "gas":
            new_gas = biased_step(current_gas, gas_min, gas_max, gas_step)
            add_cluster("N2 Volume:Regulation DN40 [m³/h]", new_gas)
        elif var == "liquid":
            new_liq = biased_step(current_liq, liq_min, liq_max, liq_step)
            add_cluster("Liquide valve:Regulation [m³/h]", new_liq)
        else:  # water
            new_water = biased_step(current_water, wlr_water_min, wlr_water_max, wlr_water_step)
            add_cluster("WLR:Manual Water [%]", new_water)

        add_cluster("Wait [s]", wait_measurements)

    # ---------- Cleanup ----------
    add_cluster("WLR:Manual Water [%]", 0.0)
    add_cluster("Wait [s]", wait_init)

    add_cluster("WLR:Manual Diesel [%]", 0.0)
    add_cluster("Wait [s]", wait_init)

    add_cluster("Liquide valve:Manual [%]", 0.0)
    add_cluster("Wait [s]", wait_init)

    add_cluster("N2 Volume:Regulation DN40 [m³/h]", 0.0)
    add_cluster("Wait [s]", wait_init)

    add_cluster("Pump:Release", 0.0)
    add_cluster("Wait [s]", wait_init)

    add_cluster("N2 Pressure:Manual [%]", 0.0)
    add_cluster("Wait [s]", wait_init)

    dimsize.text = str(step_counter)

    rough_string = ET.tostring(lvdata, encoding="unicode")
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ", encoding=None)
    xml_text = "<?xml version='1.0' standalone='yes' ?>\n" + pretty_xml

    traces = {
        "time_s": time_list,
        "gas": gas_list,
        "liquid": liq_list,
        "water": water_list_t,
        "diesel": diesel_list_t,
    }
    return xml_text, traces


if __name__ == "__main__":
    xml_text, traces = build_lv_sequence_xml_random(
        gas_min=50.0,
        gas_max=100.0,
        gas_step=5.0,
        liq_min=6.0,
        liq_max=9.0,
        liq_step=0.5,
        wlr_water_min=20.0,
        wlr_water_max=70.0,
        wlr_water_step=5.0,
        wait_init=5.0,
        wait_measurements=5.0,
        n2_pressure_percent=100.0,
        n_steps=500,
    )

    with open("sequence_lvdata_random.xml", "w", encoding="cp1252") as f:
        f.write(xml_text)

    t = traces["time_s"]
    plt.figure(figsize=(10, 6))
    plt.step(t, traces["gas"], where="post", label="Gas flow [m³/h]")
    plt.step(t, traces["liquid"], where="post", label="Liquid flow [m³/h]")
    plt.step(t, traces["water"], where="post", label="Water valve [%]")
    plt.step(t, traces["diesel"], where="post", label="Diesel valve [%]")
    plt.xlabel("Time [s]")
    plt.ylabel("Setpoint / Valve position")
    plt.legend()
    plt.tight_layout()
    plt.show()
