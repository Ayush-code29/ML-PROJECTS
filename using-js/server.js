import express from 'express'
const app = express()
app.use(express.json())
app.use(express.urlencoded({extended:true}))

app.get('/health',(req,res)=>{
    res.send("AI is working fine...")
})
app.listen(port,(req,res)=>{
    console.log("AI server is running!!!")
})