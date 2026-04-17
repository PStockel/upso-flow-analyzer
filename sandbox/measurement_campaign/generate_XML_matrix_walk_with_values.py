"""
Script to generate XML files for MPF loop (matrix) with explicit gas,
liquid, and WLR lists, selectable gas valve (DN40 / DN15), and configurable
output XML filename.
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt


def build_lv_sequence_xml(
    gas_list_values,
    liq_list_values,
    wlr_water_list,
    wlr_diesel_list,
    gas_valve="DN40",  # "DN40" or "DN15"
    wait_init=5.0,
    wait_measurements=5.0,
    n2_pressure_percent=100.0,
    repetitions=1,
    version="17.0.1f4",
):
    """
    Build the sequence XML file for the MPF loop as a matrix using explicit
    lists of gas and liquid flow rates and WLR valve positions.

    Args:
        gas_list_values: List of gas flows [m³/h] to be tested (fastest changing)
        liq_list_values: List of liquid flows [m³/h] to be tested (medium changing)
        wlr_water_list: List of water valve states [%] (slowest changing)
        wlr_diesel_list: List of diesel valve states [%] (same length as wlr_water_list)
        gas_valve: String specifying gas valve, e.g. "DN40" or "DN15"
        wait_init: Wait time between commands during initialization and changes
        wait_measurements: Wait time per measurement point
        n2_pressure_percent: N2 pressure valve position [%]
        repetitions: Repetitions of full measurement cycle
        version: LabView version of MPF software
    """
    if len(wlr_water_list) != len(wlr_diesel_list):
        raise ValueError("wlr_water_list and wlr_diesel_list must have same length")

    gas_action_prefix = f"N2 Volume:Regulation {gas_valve} [m³/h]"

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
    gas_trace = []
    liq_trace = []
    water_trace = []
    diesel_trace = []

    current_gas = None
    current_liq = None
    current_water = None
    current_diesel = None

    def record_state():
        time_list.append(time_s)
        gas_trace.append(current_gas)
        liq_trace.append(current_liq)
        water_trace.append(current_water)
        diesel_trace.append(current_diesel)

    def add_cluster(action_text, parameter_value):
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

        # Update internal state and time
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
    add_cluster("Wait [s]", wait_init)
    add_cluster("WLR:Manual Water [%]", 20.0)
    add_cluster("WLR:Manual Diesel [%]", 100.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Pump:Release", 1.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Liquide valve:Regulation [m³/h]", 3.0)
    add_cluster("Wait [s]", 5 * wait_init)
    add_cluster("N2 Pressure:Manual [%]", n2_pressure_percent)
    add_cluster("Wait [s]", wait_init)
    add_cluster(gas_action_prefix, 0.0)
    add_cluster("Wait [s]", wait_init)

    # ---- Core sequence (repeated) ----
    for _rep in range(repetitions):
        # WLR slowest changing
        for water, diesel in zip(wlr_water_list, wlr_diesel_list):
            add_cluster("WLR:Manual Water [%]", water)
            add_cluster("WLR:Manual Diesel [%]", diesel)
            add_cluster("Wait [s]", wait_init)

            # liquid medium changing
            for liq in liq_list_values:
                add_cluster("Liquide valve:Regulation [m³/h]", liq)
                add_cluster("Wait [s]", wait_init)

                # gas fastest changing
                for gas in gas_list_values:
                    add_cluster(gas_action_prefix, gas)
                    add_cluster("Wait [s]", wait_measurements)

    # ---- Cleanup ----
    add_cluster("WLR:Manual Water [%]", 0.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("WLR:Manual Diesel [%]", 0.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Liquide valve:Manual [%]", 0.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster(gas_action_prefix, 0.0)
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
        "gas": gas_trace,
        "liquid": liq_trace,
        "water": water_trace,
        "diesel": diesel_trace,
    }

    return xml_text, traces


if __name__ == "__main__":
    # Example usage with explicit lists, DN15 valve, and custom filename
    xml_filename = "sequence_lvdata_matrix_DN40.xml"

    xml_text, traces = build_lv_sequence_xml(
        gas_list_values=[20.0, 50.0, 100.0, 150.0],
        liq_list_values=[2.0, 3.0, 4.0, 5.0],
        wlr_water_list=[0.0, 20.0, 40.0, 60.0, 100.0],
        wlr_diesel_list=[100.0, 100.0, 100.0, 100.0, 0.0],
        gas_valve="DN40",  # switch between "DN40" and "DN15"
        wait_init=5.0,
        wait_measurements=300.0,
        n2_pressure_percent=100.0,
        repetitions=1,
    )

    with open(xml_filename, "w", encoding="cp1252") as f:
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
