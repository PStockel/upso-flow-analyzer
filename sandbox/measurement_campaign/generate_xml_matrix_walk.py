"""Script to generate XML files for MPF loop (matrix)"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt


def frange(start, stop, step):
    """
    Generate list of equidistant values from start to stop and step size.

    Args:
        start: Start value
        stop: Stop value
        step: Step size of values

    Returns:
        List of generated values
    """

    values = []
    x = float(start)
    step = float(step)
    while x <= float(stop) + 1e-9:
        values.append(round(x, 14))
        x += step
    return values


def build_lv_sequence_xml(
    gas_min,
    gas_max,
    gas_step,
    liq_min,
    liq_max,
    liq_step,
    wlr_water_list,
    wlr_diesel_list,
    wait_init=5.0,
    wait_measurements=5.0,
    n2_pressure_percent=100.0,
    repetitions=1,
    version="17.0.1f4",
):
    """
    Build the sequence XML file for the MPF floop as a matrix. That means that all
    possible pertubations of flow states - water, oil, and gas - are systematically
    tested. Note that the WLR cannot be set directly in the flow loop; therefore,
    the XML ranges the water and diesel valve settings as defined in 'wlr_water_list'
    and 'wlr_diesel_list' (see example for details). The generated XML file is saved
    in the working directory.

    Args:
        gas_min: Minimum gas flow
        gas_max: Maximum gas flow
        gas_step: Step size of gas flow
        liquid_min: Minimum liquid flow
        liquid_max: Maximum liquid flow
        liquid_step: Step size of liquid flow
        wlr_water_list: List of water valve states to be tested
        wlr_diesel_list: List of diesel valve states to be tested
        wait_init: Wait time between each command
        wait_measurements: Wait time between consecutive measurements,
            i.e., this it the time per measurement
        n2_pressure_percent: Position of the N2 pressure valve. Typically, 
            this value is set to 100%
        repetitions: Repititions of full measurement cycle
        version: LabView version of MPF software
    """

    if len(wlr_water_list) != len(wlr_diesel_list):
        raise ValueError("wlr_water_list and wlr_diesel_list must have same length")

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
    current_diesel = None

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
    add_cluster("Liquide valve:Regulation [m³/h]", 3)
    add_cluster("Wait [s]", 5*wait_init)
    add_cluster("N2 Pressure:Manual [%]", n2_pressure_percent)
    add_cluster("Wait [s]", wait_init)
    add_cluster("N2 Volume:Regulation DN40 [m³/h]", 0)
    add_cluster("Wait [s]", 10*wait_init)

    # ---- Core sequence (repeated) ----
    gas_values = frange(gas_min, gas_max, gas_step)
    liq_values = frange(liq_min, liq_max, liq_step)

    for _rep in range(repetitions):
        # WLR slowest changing
        for water, diesel in zip(wlr_water_list, wlr_diesel_list):
            add_cluster("WLR:Manual Water [%]", water)
            add_cluster("WLR:Manual Diesel [%]", diesel)
            add_cluster("Wait [s]", wait_init)

            # liquid medium changing
            for liq in liq_values:
                add_cluster("Liquide valve:Regulation [m³/h]", liq)
                add_cluster("Wait [s]", wait_init)

                # gas fastest changing
                for gas in gas_values:
                    add_cluster("N2 Volume:Regulation DN40 [m³/h]", gas)
                    add_cluster("Wait [s]", wait_measurements)

    # ---- Cleanup ----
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
    xml_text, traces = build_lv_sequence_xml(
        gas_min=50.0,
        gas_max=250.0,
        gas_step=40.0,
        liq_min=2.0,
        liq_max=6.0,
        liq_step=0.8,
        wlr_water_list=[0.0, 35.0, 60.0, 100.0],
        wlr_diesel_list=[100.0, 100.0, 100, 0.0],
        wait_init=60.0,
        wait_measurements=120.0,
        n2_pressure_percent=100.0,
        repetitions=1,
    )

    with open("sequence_lvdata.xml", "w", encoding="cp1252") as f:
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
