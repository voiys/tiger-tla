# Records assets/java-vs-tiger-tla.gif: Java TLC and tiger-tla on the same spec.
# Run from a folder holding MCLamportMutex.tla, MCLamportMutex.cfg and LamportMutex.tla
# (examples/tlaplus-examples/lamport_mutex) plus tla2tools.jar, with java and tiger-tla
# on PATH:  vhs java-vs-tiger-tla.tape
Output java-vs-tiger-tla.gif

Set Shell "bash"
Set FontSize 15
Set Width 1280
Set Height 760
Set Padding 24
Set TypingSpeed 35ms
Set Theme "GitHub Dark"

Hide
Type "export PS1='$ ' TIMEFORMAT=$'\nwall time: %Rs' && clear"
Enter
Show

Type "time java -jar tla2tools.jar -workers auto MCLamportMutex.tla"
Sleep 400ms
Enter
Wait@90s /^\$$/
Sleep 2s

Type "time tiger-tla -workers auto MCLamportMutex.tla"
Sleep 400ms
Enter
Wait@30s /^\$$/
Sleep 4s
