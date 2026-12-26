import { config, configDotenv } from 'dotenv'
import express from 'express'
configDotenv()
const app = express()
const port = process.env.port || 3000
app.use(express.json())
app.use(express.urlencoded({extended:true}))
app.get('/health',(req,res)=>{
    res.send("AI is working fine...")
})
app.listen(port,(req,res)=>{
    console.log("AI server is running!!!",port)
})