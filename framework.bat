:: Useful commands:

:: cd <directory>
:: copy path\to\file destination\path
:: xcopy path\to\dirs destination\path /E
:: rmdir "<dir_name>" /s /q
:: ren path\to\file <name>
:: del /F /Q path\to\file 

:: Options:

:: n_reps=[rep_1, rep_2, rep_3, rep_4, rep_5]
:: variant=[ilp, hm, im]
:: variant_threshold=[0, 1]
:: epsilon_values=<float>
:: classifier_type=[xgboost, random_forest, logistic]

set n_reps=rep_1 rep_2 rep_3 rep_4 rep_5
set variant=ilp hm im
set variant_threshold=0.9
set epsilon_values=0.1 0.25 0.5 0.75 1.0
set classifier_type=xgboost random_forest logistic

for /D %%p IN ("Results\*") DO (
	del /s /f /q %%p\*.*
	for /f %%f in ('dir /ad /b %%p') do rd /s /q %%p\%%f
	rmdir "%%p" /s /q
)

for /D %%p IN ("Input\*") DO (
	del /s /f /q %%p\*.*
	for /f %%f in ('dir /ad /b %%p') do rd /s /q %%p\%%f
)

for /D %%p IN ("Output\*") DO (
	del /s /f /q %%p\*.*
	for /f %%f in ('dir /ad /b %%p') do rd /s /q %%p\%%f
)

for %%r in (%n_reps%) do (

	mkdir Results\%%r

	copy Data\Output\%%r\Training\* Input\Training
	copy Data\Output\%%r\Validation\* Input\Validation
	copy Data\Output\%%r\Test\* Input\Test	

	for %%v in (%variant%) do (
			
		mkdir Results\%%r\%%v	
				
		for %%x in (%epsilon_values%) do (

			for %%c in (%classifier_type%) do (

				python framework.py %%v %variant_threshold% %%c %%x

				copy Output\Metrics\%%c.txt Results\%%r\%%v
				ren Results\%%r\%%v\%%c.txt %%x_%%c.txt
				
			)

		)
		
	)

)
				













