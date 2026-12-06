Wait-Process -Id 13840 -ErrorAction SilentlyContinue
$py = 'C:\repos\hub-options\.venv\Scripts\python.exe'
Set-Location C:\repos\hub-options
& $py scripts/run_unsat_pilot.py --stage bank --datasets empathetic massive_sw massive_am mtop_en wos --cap 3
& $py scripts/run_unsat_pilot.py --stage extend --datasets empathetic massive_sw massive_am mtop_en wos --cap 3
