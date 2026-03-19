"""Script to generate XML files for MPF loop (slugs)"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt

def build_lv_sequence_xml_slug(
    gas_set,
    liq_set,
    water_set,
    diesel_set,
    wait_init=5.0,
    slug_period=60.0,
    slug_duration=10.0,
    slug_number=5,
    n2_pressure_percent=100.0,
    version="17.0.1f4",
):
    """
    Build the sequence XML file for the MPF floop as a slugs. That means that a fixed
    liquid and gas flow is set; then, the liquid valve is fully opened in regular steps
    to mimick the behavior of slug flow. The properties of the slugs, i.e., period or
    duration, can be set with the input parameters.

    Args:
        gas_set: Default value of gas flow
        liquid_set: Default value of liquid flow
        water_set: Default position of water valve
        diesel_set: Default position of diesel valve
        wait_init: Wait time between each command
        slug_prediod: Duration between two consecutive slug events
        slug_duration: Duration of each slug event
        slug_number: Number of total slug events
        n2_pressure_percent: Position of the N2 pressure valve. Typically, 
            this value is set to 100%
        version: LabView version of MPF software
    """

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

        # update internal state and time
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

    # ---------- Init: use provided setpoints ----------
    add_cluster("Wait [s]", wait_init)
    add_cluster("WLR:Manual Water [%]", water_set)
    add_cluster("WLR:Manual Diesel [%]", diesel_set)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Pump:Release", 1.0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("Liquide valve:Regulation [m³/h]", liq_set)
    add_cluster("Wait [s]", 5 * wait_init)
    add_cluster("N2 Pressure:Manual [%]", n2_pressure_percent)
    add_cluster("Wait [s]", wait_init)
    add_cluster("N2 Volume:Regulation DN40 [m³/h]", 0)
    add_cluster("Wait [s]", wait_init)
    add_cluster("N2 Volume:Regulation DN40 [m³/h]", gas_set)
    add_cluster("Wait [s]", 10 * wait_init)

    # ---------- Slug sequence ----------
    for i in range(slug_number):

        # open liquid valve to 100 % (manual)
        add_cluster("Liquide valve:Manual [%]", 100.0)

        # keep slug
        add_cluster("Wait [s]", slug_duration)

        # return to regulation at liq_set
        add_cluster("Liquide valve:Regulation [m³/h]", liq_set)

        # wait after slug
        add_cluster("Wait [s]", slug_period)

    # ---------- Cleanup (same as before) ----------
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

xml_text, traces = build_lv_sequence_xml_slug(
    gas_set=50.0,
    liq_set=3.0,
    water_set=30.0,
    diesel_set=100.0,
    wait_init=5.0,
    slug_period=60.0,
    slug_duration=10.0,
    slug_number=10,
    n2_pressure_percent=100.0,
)

with open("sequence_lvdata_slug.xml", "w", encoding="cp1252") as f:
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
