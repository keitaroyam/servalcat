"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology
    
This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import argparse
import functools
import importlib
import sys
import traceback
from servalcat.utils import logger

MODULES = dict(
    shiftback="servalcat.spa.shiftback",
    refine_spa="servalcat.spa.run_refmac",
    refine_cx="servalcat.xtal.run_refmac_small",
    fsc="servalcat.spa.fsc",
    fofc="servalcat.spa.fofc",
    trim="servalcat.spa.shift_maps",
    translate="servalcat.spa.translate",
    localcc="servalcat.spa.localcc",
    sigmaa="servalcat.xtal.sigmaa",
    fw="servalcat.xtal.french_wilson",
    #show="servalcat.utils.show",
    util="servalcat.utils.commands",
    refmac5="servalcat.refmac.refmac_wrapper",
    refine_geom="servalcat.refine.refine_geom",
    refine_spa_norefmac="servalcat.refine.refine_spa",
    refine_xtal_norefmac="servalcat.refine.refine_xtal",
)

STANDALONE_COMMANDS = dict(
    servalcat_refine_xtal="refine_xtal_norefmac",
    servalcat_refine_spa="refine_spa_norefmac",
    servalcat_refine_geom="refine_geom",
)

def test_installation():
    import packaging.version
    import pandas
    vers = logger.dependency_versions()
    pandas_ver = packaging.version.parse(vers["pandas"])
    numpy_ver = packaging.version.parse(vers["numpy"])
    msg_unknown = "Unexpected error occurred (related to numpy+pandas). Please report to authors with the result of servalcat -v."
    msg_skip = "If you want to ignore this error, please specify --skip_test."
    ret = True
    
    try:
        x = pandas.DataFrame(dict(x=[2j]))
        x.merge(x)
    except TypeError:
        ret = False
        if pandas_ver >= packaging.version.parse("1.3.0") and numpy_ver < packaging.version.parse("1.19.1"):
            print("There is a problem in pandas+numpy. Please update numpy to 1.19.1 or newer (or use pandas < 1.3.0).")
        else:
            print(traceback.format_exc())
            print(msg_unknown)
    except:
        print(traceback.format_exc())
        print(msg_unknown)
        ret = False

    if not ret:
        print(msg_skip)
        
    return ret
# test_installation()

def main(command=None):
    if "-v" in sys.argv[1:] or "--version" in sys.argv[1:]:
        logger.write_header(head="", show_command=False)
        return

    if command in STANDALONE_COMMANDS:
        prog = command
        subcmd = STANDALONE_COMMANDS[command]
        mod = importlib.import_module(MODULES[subcmd])
        parser = argparse.ArgumentParser(prog=prog)
        mod.add_arguments(parser)
        parser.add_argument("--skip_test", action="store_true", help="Skip installation test")
        if "-v" not in parser._option_string_actions:
            parser.add_argument("-v", "--version", action="store_true")
        parser.add_argument("--logfile")
        args = parser.parse_args()
        args.command = subcmd
    else:
        prog = "servalcat"
        parser = argparse.ArgumentParser(prog="servalcat",
                                         description="A tool for model refinement and map calculation for crystallography and cryo-EM SPA.")
        parser.add_argument("--skip_test", action="store_true", help="Skip installation test")
        parser.add_argument("-v", "--version", action="store_true")
        parser.add_argument("--logfile")
        subparsers = parser.add_subparsers(dest="command")

        cmd = next((a for i, a in enumerate(sys.argv[1:])
                    if a in MODULES and (i == 0 or sys.argv[i] != "--logfile")), None)
        mod = importlib.import_module(MODULES[cmd]) if cmd else None
        for n in MODULES:
            p = subparsers.add_parser(n)
            if n == cmd:
                mod.add_arguments(p)

        args = parser.parse_args()

    if args.command == "util" and not args.subcommand:
        print("specify subcommand.")
    elif args.command in MODULES:
        if not args.skip_test and not test_installation():
            return
        if hasattr(mod, "set_prefix"):
            mod.set_prefix(args)
        if not args.logfile:
            if getattr(args, "output_prefix", None):
                args.logfile = args.output_prefix + ".log"
            else:
                args.logfile = "servalcat.log"
        logger.set_file(args.logfile)
        logger.write_header(command=prog)
        try:
            mod.main(args)
        except SystemExit as e:
            logger.error(str(e))
            sys.exit(1)
        logger.exit_success()
        logger.close()
    else:
        parser.print_help()

# main()

for _cmd_name in STANDALONE_COMMANDS:
    globals()[_cmd_name] = functools.partial(main, _cmd_name)

if __name__ == "__main__":
    main()

